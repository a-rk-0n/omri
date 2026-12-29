# OMRI Preprint #31 (`OMRI-TF4K-FREEGEN-36P`): Zero-Wraparound 2026-v2 Corpus, Full `36`-Prompt `Rollout-16` & Free-Running `32`-Step Oracle-Surprisal Replication Using Frozen `OMRI v1.3.2`

**Author:** Mike Mantush (ORCID: [`0009-0004-8539-6661`](https://orcid.org/0009-0004-8539-6661)), Arkon Research  
**Frozen Software Under Test:** `OMRI v1.3.2` ([`10.5281/zenodo.25680366`](https://doi.org/10.5281/zenodo.25680366), `omri_bundle_sha256: 6ae4ae04320cac82e6728fcf950c069e65eb3b5ea5739fb77c3e6e67b3d5a724`, **`0` modifications to `omri/` package code**; `Apache-2.0` software, `CC-BY-4.0` paper/data)  
**External Pre-Registration DOI (Published *Strictly Before* Any `#31` GPU Forward Pass):** [`10.5281/zenodo.25739077`](https://doi.org/10.5281/zenodo.25739077) (Concept [`10.5281/zenodo.25739076`](https://doi.org/10.5281/zenodo.25739076), UTC **`2026-12-29T04:47:47Z`**, `prespec SHA-256: 653f88e4e14e59633c9f54e16d8a9bbbebf4c5c370e989f7c08dd1fd6c94fe5a`, `corpus_2026_v2 SHA-256: d62e13f674b2714dbf72d346a137f5f9e97489aa0c0e6a1d856878dafab95f17`, **`prereg_timestamp_violations = 0`**, first shard launch **`2026-12-29T04:58:58Z` [`+671 s` post-DOI]**, last launch `2026-12-29T10:53:18Z`)  
**Parent Studies:** Direct `model_id`-fresh extension of Preprint `#30` ([`10.5281/zenodo.25736210`](https://doi.org/10.5281/zenodo.25736210); pre-reg [`10.5281/zenodo.25733260`](https://doi.org/10.5281/zenodo.25733260)), `#29` ([`10.5281/zenodo.25730779`](https://doi.org/10.5281/zenodo.25730779)), and `#28` ([`10.5281/zenodo.25714462`](https://doi.org/10.5281/zenodo.25714462)) — **`0` exact `model_id` overlap with `#28/#29/#30` or `#29` pilot**, `0%` `WikiText-2`, `0` document wraparound  
**Motto:** *`Science ≈ Result(Criticism) | Honesty, Reproducibility, Openness`*

> **Publication Status Disclosure:** Self-deposited CERN Zenodo scientific preprint; **not** peer-reviewed by an academic journal or conference. **`24` locked institutional `[0.8B–4.5B]` pure-Transformer RoPE checkpoints (`17 GQA + 7 MHA`) → `23/24` completed `OK` (`16 GQA + 7 MHA`, peak VRAM `3.56–11.67 GiB`; `1` GQA tokenizer-load attrition `bielik_1p5b_ung`†, HTTP 404 on `tokenizer.model`, no post-hoc replacement)** across `23` distinct ephemeral free-tier Google Colab **`1× Tesla T4 (sm_75, NO FlashAttention-2)`** sessions (`torch 2.14.1+cu130`, `CUDA 13.0`, pinned `transformers 5.20.2`, **`1` shared LF-only `pip_freeze.txt`**, `lines SHA-256: e12b52b5a5045a37...`, `file LF SHA-256: 84e6ed81ee6c316a...`, backends: `{'eager_fp32_attn': 4, 'eager': 19}`, **`0` layers / `0 B` CPU offload**, **`trust_remote_code = False`**, `max rollout16 step-0 KL diff = 0.00e+00`, `max freegen32 step-0 KL diff = 0.00e+00`, `max |DiD(s=0) − H1| = 4.80e-07`).
>
> **STRICT FAIL-CLOSED RESULT (`G = 13 < G_min = 14` → `4/4 UNTESTABLE; 0/4 confirmatory rejections` on Gated Primary):** Despite `24/24` distinct `tokenizer_sha256` files in the pre-registration roster audit (`23/23` runtime-verified among completed `OK` models), `7` Qwen-BPE-compatible checkpoints collapsed onto the identical `bank4k_sha256` (`0559112c`), yielding `G = 13` clusters — **one cluster below pre-registered `G_min = 14`**. Zero post-hoc threshold relaxation is applied: primary `Holm(4)` and composite `IUT` conjunction are formally **`UNTESTABLE`** (`null`/`—`). **Pre-GPU foreseeability disclosure:** because `bank4k_sha256` is deterministic from tokenizer + corpus, this 7-way collapse was computable before minting `10.5281/zenodo.25739077` and capped attainable `G_max` at `18` (`24 − 6`, assuming excluded `bielik_1p5b_ung` did not share `0559112c`; its `tok12` `04d51130a7b0` differs from all `7` Qwen-cluster members) even if all `24` passed (so power rows `G = 24/22/20` were unattainable — a pre-registration design defect). Crucially, **`all_OK` (`G = 17 ≥ 14`, NO `G1_llr4k` gate applied; still conditioned on completing `OK` `23/24`)**, `canonical_org`-collapsed (`G = 15`), and `base_lineage`-collapsed (`G = 17`) strata all exceed `G_min = 14` and are reported strictly as **non-confirmatory** sensitivity results (`reject_holm4 = False` preserved).

---

## Abstract

Preprint `#30` ([`10.5281/zenodo.25736210`](https://doi.org/10.5281/zenodo.25736210)) replicated static `4K` PyramidKV effects (`H1`, `H2`), while leaving four critiques open: (i) low power and `12p`-vs-`36p` mismatch on `Rollout-16` `H3` (`G = 14`, `p_Holm = 0.1058`), (ii) within-bank `13`-gram max overlap reaching `0.7878` due to cyclic document wraparound, (iii) absence of **free-running (non-teacher-forced) generation**, and (iv) no `Holm` correction across gate-robust conjunction maxima. Here we execute an externally pre-registered (`10.5281/zenodo.25739077`, `0` timestamp violations) **`model_id`-fresh extension (`24` locked: `17 GQA + 7 MHA`, `24/24` distinct `tokenizer_sha256` files in pre-reg roster audit; `23/24` completed `OK`: `16 GQA + 7 MHA`, `23/23` runtime-verified; `0` exact `model_id` overlap with `#28/#29/#30` or `#29` pilot; among locked `24`: `10` `new_org` models across `8` distinct orgs and `14` fresh `tok12` hashes; among `23 OK`: `9` `new_org` models across `7` distinct orgs and `13` fresh `tok12` hashes / `10` `tokOL`)** on strictly frozen **`OMRI v1.3.2`** (`10.5281/zenodo.25680366`) using an enlarged **zero-wraparound `2026-v2` corpus** (`PROSE`: `642` arXiv 2026 abstracts; `CODE`: `403` GitHub Apache-2.0 post-`2026-06` files; `JSONLOG`: `1273` Crossref+OpenAlex JSON records). Source-corpus screening achieved **`ANY_vs_P30_13gram_hits = 0`** and cross-study **`WikiText-2` / `#22–#29` bank maxima = `0.0000`**; constructed prompt-bank **`eval36` within-bank *max* Jaccard** dropped `111×` (`0.7878 → 0.00711`, mean `0.00007`; while cross-study constructed-bank **`vs #30` max was nonzero: `0.0007–0.0009` [mean `0.0008`]**).

1. **Primary Confirmatory Verdict — `4/4 UNTESTABLE; 0/4 Confirmatory Rejections` (`G = 13 < G_min = 14`, Strict Fail-Closed):** Unchanged `#29` `G1_llr4k` passed **`19/23` (`15 GQA + 4 MHA`; `13/23` strict [`11 GQA + 2 MHA`])** vs **`2/23` legacy `#28` `raw_argmax`** (`raw` mean `10.00/24`, `delim` mean `10.22/24`, `P_16way>0.50` mean `20.00/24`, `mean LLR_lse = +5.04` nats). However, `7` Qwen-BPE-compatible models collapsed onto `bank4k_sha256` `0559112c` (`19 − 6 = 13` clusters) — a collapse **computable pre-DOI (`G_max = 18`, assuming excluded `bielik_1p5b_ung` did not share `0559112c`)**. Zero post-hoc relaxation is applied: primary `Holm(4)`, composite `IUT`, and `Holm(4)` across composite conjunction maxima **all output `UNTESTABLE` / `null` (`—`)** (no confirmatory claim is made; the un-adjusted raw conjunction maxima `max(p_G1_raw, p_allOK_raw)` are `4.88e-04`, `2.44e-04`, `0.010010`, and **`0.478394`** — showing `H4` would fail `IUT` even if gated `G ≥ 14`).
2. **Evaluable Un-Gated Stratum — `all_OK` (`G = 17 ≥ 14`, No `G1_llr4k` Gate Applied, Conditioned on Completing `OK` `23/24`; *Non-Confirmatory*) vs Descriptive Gated `G = 13`:** Across all `23 OK` models, gate-outcome correlations are strong — `ρ(LLR_lse, H1) = +0.6937` (`p = 4.00e-04`), `ρ(LLR_lse, H3) = +0.7125` (`p = 2.00e-04`), `ρ(LLR_lse, H4) = +0.3725` (`p = 0.080196`) — **associated (non-causally) with `19%` (`H1`), `21%` (`H3`), and `66%` (`H4`) lower un-gated estimates** compared to gated `G = 13` (`reject_holm4 = False` strictly retained):
   - **`H1` (Static `4K` `2×2` DiD, `36p`):** un-gated `all_OK` **`+0.1914` nats** (`p_Holm(4) = 6.41e-04`); gated desc. `+0.235040` (`12/1/0`, `p_2s = 4.88e-04`, **`p_Holm(4) = —`**) — **`UNTESTABLE`**.
   - **`H2` (Static `4K` `pyr_propR − pyr_fixedR`, `36p`):** un-gated `all_OK` **`-0.1985` nats** (`p_Holm(4) = 3.05e-04`); gated desc. `-0.235165` (`0/13/0`, `p_2s = 2.44e-04`, **`p_Holm(4) = —`**) — **`UNTESTABLE`**.
   - **`H3` (Rollout-16 `4K` `2×2` DiD, *all* `36p`, `s=0 ≡ H1` within `4.8e-07`):** un-gated `all_OK` **`+0.0408` nats** (`p_Holm(4) = 0.018677`); gated desc. `+0.051542` (`4.36%` of matched `pyr_fixedR` `1.1826`; `11/2/0`, `p_2s = 0.010010`, **`p_Holm(4) = —`**) — **`UNTESTABLE`**.
   - **`H4` (Free-Running `32`-Step Oracle-Surprisal Gap [`oGap`] `2×2` DiD, `12p`, `0` teacher forcing) — *INCONCLUSIVE / FRAGILE (NS on `all_OK`)*:** un-gated `all_OK` **`+0.0148` nats (`p_Holm(4) = 0.478394`, NS)**; gated desc. `+0.043062` (`11.17%` of `0.3856`; `9/4/0`, `p_2s = 0.045410`, `LOLO = 4/13`, **`p_Holm(4) = —`**) — **`UNTESTABLE`**.
3. **Matched `36p` Stepwise `DiD(s)` & Tight `H3` `TOST` (*Exploratory / Unadjusted*):** Across all `36` prompts, gated `DiD(s)` transitions from `+0.2350` (`s = 0`) to `+0.0579` (`s = 1..7`, `p = 0.007324`) and `+0.0230` (`s = 8..15`, `p = 0.123291`); paired `(s=1..7) − (s=8..15)` = **`+0.0349`** (`p = 0.014893`). On `H3`, tight paired-ratio `±5%` `TOST` is **NOT** equivalent (`p = 0.318237`, `NO`), `±0.05` `p = 0.532959` (`NO`), while wide `±0.10` (`8.5%` of matched baseline) passes nominal equivalence (`p = 0.012085`, `EQ`) — compatible with a small nonzero effect.

---

## 1. Pre-Registration Governance, Zero-Wraparound `2026-v2` Corpus & Shingle Audits

- **`2026-v2` Corpus (`zero_wikitext2 = True`, `zero_synthetic_distractors = True`, `zero_wraparound_enforced = True`):** `omri_paper31_corpus_2026_v2.json` (`SHA-256: d62e13f674b2714dbf72d346a137f5f9e97489aa0c0e6a1d856878dafab95f17`) bundles `642` 2026 `arXiv` abstracts (`970,531` chars; `2` rejected vs `#30`), `403` post-`2026-06` `GitHub` `Apache-2.0` files (`824,923` chars; `93` rejected vs `#30`, `6` pairwise `>0.10`), and `1273` post-`2026-06` `Crossref+OpenAlex` JSON records (`470,355` chars; `201` pairwise `>0.10`). Cross-genre `13`-gram Jaccard = `0.00000000` (all 3 pairs); `ANY_vs_P30_13gram_hits = 0`.
- **Within-Bank & Cross-Study `13`-Gram Shingle Audits (Across `23` `OK` Models):** `eval36` exact duplicates: `0` · `eval36` mean pairwise: `0.00005–0.00009 (mean 0.00007)` · `eval36` **max pairwise**: `0.0031–0.0071 (mean 0.0041)` · `all60` (gate+eval) max pairwise: `0.0031–0.0192 (mean 0.0127)` · vs `#22–#27`: `0.0000–0.0000 (mean 0.0000)` · vs `#28`: `0.0000–0.0000 (mean 0.0000)` · vs `#29`: `0.0000–0.0000 (mean 0.0000)` · vs `#30` *(constructed prompt bank, distinct from source-corpus `ANY_vs_P30_13gram_hits = 0`)*: `0.0007–0.0009 (mean 0.0008)` · vs `WikiText-2`: `0.0000–0.0000 (mean 0.0000)`. *Audit check on equal word-level overlap across distinct `bank4k_sha256` hashes:* `fox1_1p6b` (`e8be1ac5`) and `gemma2_2b_elm` (`e862e105`) share `wb_mean = 6.9037e-5` / `wb_max = 0.004221` because both select identical source-document text windows at the shared seed while differing in token IDs; `dolphin3_l32_3b` (`b84a0544`, `6.3835e-5`) and `granite41_3b` (`58fa4799`, `6.3848e-5`) differ at the 5th significant digit and share a `1/327 = 0.003058` overlapping shingle pair (`16` unique `(wb_mean, wb_max)` pairs across `23` `OK` models; `7` share `0559112c`).
- **Statistical Design & Standalone Estimand Definitions (Locked in `10.5281/zenodo.25739077`):** Full-rank-4 contrast matrix across `12` disjoint endpoint columns (`static 4K`, `roll16 36p`, `freegen32 12p`). **DiD orientation:** `(pyr_fixedR − inv_fixedR) − (pyr_propR − inv_propR)` (positive = PyramidKV vs inverted hurts more under fixed recent window `R = 500` than proportional `R = ⌈(K_l − 4)/2⌉`, `S = 4` sink tokens, `T_ctx = 3968`, `K_mean = 1004`). **KL direction:** `KL(full || arm)` (nats). **Teacher-forcing source (`Rollout-16`, `36p`):** full-cache greedy reference tokens (`s = 0..15`). **Free-running `32`-step (`12p`, prompt indices `[0, 3, 6, 9]` per genre):** greedy arm trajectories `y_arm` (`0` teacher forcing, `max_total_len ≤ 4096`) scored by the **full-cache model's oracle surprisal `NLL_full(y_arm)`** (per-token mean nats); **`oGap`** = `NLL_full(y_arm) − NLL_full(y_full)`; **divergence time `τ`** = first step `s` where `y_arm[s] ≠ y_full[s]` (right-censored at `16` or `32`); **`EM@k`** = `P(τ ≥ k) = S(k − 1)`; **`RMST(k)`** = `∑_{s=0}^{k-1} S(s)`; **`u4g`** = unique-4-gram ratio. Exact `2^G` two-sided sign-flip tests on `bank4k_sha256` clusters (`G_min = 14`, assuming independent clusterwise sign symmetry) + expected-sign concordance + monotone `Holm(4)` (`α_FWER = 0.05`). **Gate-Robust Conjunction (`IUT`) & multiplicity algorithm:** `GATE_ROBUST_CONJUNCTION_PASS` requires `p_Holm(4) ≤ 0.05` with matching sign in *both* `G1_llr4k` and nested `all_OK`; our JSON archives both `Holm(4)` across componentwise-adjusted maxima (`max(p_G1_holm4, p_allOK_holm4)`) and `Holm(4)` across raw maxima (`max(p_G1_raw, p_allOK_raw)`) for transparency. Because gated `G = 13 < G_min = 14`, **all official `IUT` / `Holm(4)`-on-maxima outputs remain `UNTESTABLE` / `null` (`—`)** (zero confirmatory output).
- **Pre-GPU Step-Down `Holm(4)` Monte Carlo Power Table (`2,500` draws, MC SE `≈ ±0.01`, locked in `10.5281/zenodo.25739077`; `*` = unattainable under pre-DOI `G_max = 18` cap from `0559112c` collapse):**

| `G` | Assumed `(d_H1, d_H2, d_H3, d_H4)` | `H1` Power | `H2` Power | `H3` Power | `H4` Power |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `24`* | `[0.75, 1.15, 0.45, 0.5]` | `0.873` | `0.998` | `0.484` | `0.570` |
| `24`* | `[0.75, 1.15, 0.6, 0.6]` | `0.899` | `0.998` | `0.757` | `0.766` |
| `24`* | `[0.85, 1.25, 0.8, 0.7]` | `0.969` | `1.000` | `0.954` | `0.892` |
| `22`* | `[0.75, 1.15, 0.45, 0.5]` | `0.837` | `0.996` | `0.421` | `0.494` |
| `22`* | `[0.75, 1.15, 0.6, 0.6]` | `0.863` | `0.996` | `0.681` | `0.687` |
| `22`* | `[0.85, 1.25, 0.8, 0.7]` | `0.954` | `1.000` | `0.930` | `0.860` |
| `20`* | `[0.75, 1.15, 0.45, 0.5]` | `0.781` | `0.990` | `0.371` | `0.442` |
| `20`* | `[0.75, 1.15, 0.6, 0.6]` | `0.812` | `0.988` | `0.640` | `0.630` |
| `20`* | `[0.85, 1.25, 0.8, 0.7]` | `0.929` | `0.999` | `0.899` | `0.828` |
| `18` | `[0.75, 1.15, 0.45, 0.5]` | `0.722` | `0.978` | `0.326` | `0.394` |
| `18` | `[0.75, 1.15, 0.6, 0.6]` | `0.766` | `0.978` | `0.561` | `0.561` |
| `18` | `[0.85, 1.25, 0.8, 0.7]` | `0.881` | `0.994` | `0.851` | `0.746` |
| `16` | `[0.75, 1.15, 0.45, 0.5]` | `0.648` | `0.947` | `0.286` | `0.332` |
| `16` | `[0.75, 1.15, 0.6, 0.6]` | `0.670` | `0.951` | `0.478` | `0.486` |
| `16` | `[0.85, 1.25, 0.8, 0.7]` | `0.822` | `0.989` | `0.786` | `0.675` |
| `14` | `[0.75, 1.15, 0.45, 0.5]` | `0.542` | `0.900` | `0.220` | `0.258` |
| `14` | `[0.75, 1.15, 0.6, 0.6]` | `0.566` | `0.912` | `0.427` | `0.422` |
| `14` | `[0.85, 1.25, 0.8, 0.7]` | `0.730` | `0.963` | `0.681` | `0.586` |

- **Provenance Digests (`SHA-256`):** `prespec = 653f88e4e14e59633c9f54e16d8a9bbbebf4c5c370e989f7c08dd1fd6c94fe5a` · `corpus_v2 = d62e13f674b2714dbf72d346a137f5f9e97489aa0c0e6a1d856878dafab95f17` · `omri_bundle = 6ae4ae04320cac82e6728fcf950c069e65eb3b5ea5739fb77c3e6e67b3d5a724` · `empirical = 4d65e16921cef865f9941c8bfa66fad30a858bc4e3ad86ddd36966acbe382a50` · `sensitivity = 4321e285a4b5c3d122a46d58727e098a34c1e4d9dff2089e2e7cb8fc23f79a57` · `verifier_py = ff611e119b3bc403ba90bd26d69c9710509f65628d9df4f6a6890a56b29494bc` · `pip_freeze_lines = e12b52b5a5045a37a3562c637ad59088d559b7198bd3491ee48eebfaac704548` · `pip_freeze_file_lf = 84e6ed81ee6c316a64ace0d135a08328d6ccfe3e37b1f78bdc0c9126bc6e9ab7`

---

## 2. Fresh `24`-Model Institutional Cohort Roster (`0` Exact `model_id` Overlap w/ `#28/#29/#30`)

### Table 1. Locked `24`-Model Roster (`17 GQA + 7 MHA` locked; `16 GQA + 7 MHA` OK; `15 GQA + 4 MHA` gated): Novelty, Unchanged `G1_llr4k` & `H1 / H2 / H3 / H4`

| `family_id` (`model_id`) | Org / Grp (`Novelty`, `tokOL`) | (`H_q`,`H_kv`,`D`,`L`) `FP16 GiB` | `bank4k[:8]` / `be` | `G1_llr4k` (`P_16>0.5`, `LLR_lse`, raw, delim) | `H1` Static | `H2` `propR−fixedR` | `H3` `Roll16 36p` | `H4` `Free32 oGap` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `arch_router_1p5b` (`katanemo/Arch-Router-1.5B`) | `Katanemo` / **`GQA`** (`NEW_ORG_DERIV_QWEN25`, `tokOL`) | (12,2,128,28) `2.88` | `0559112c` / `eager_fp32_attn` | `23/24` (`+6.48`, raw `12`, delim `7`, `✓S`) | `+0.6593`* | `-0.6593` | `+0.0980` | `-0.0171` |
| `danube3_4b_base` (`h2oai/h2o-danube3-4b-base`) | `H2O_ai` / **`GQA`** (`SAME_ORG_BASE`, `freshTok`) | (32,8,120,24) `7.38` | `cdf6e464` / `eager` | `22/24` (`+5.94`, raw `12`, delim `9`, `✓S`) | **`+0.7546`** | `-0.7064` | `+0.1444` | `-0.0539` |
| `dolphin3_l32_3b` (`cognitivecomputations/Dolphin3.0-Llama3.2-3B`) | `CogComp` / **`GQA`** (`NEW_ORG_DERIV_LLAMA32`, `freshTok`) | (24,8,128,28) `5.98` | `b84a0544` / `eager` | `22/24` (`+7.60`, raw `17`, delim `6`, `✓SR`) | **`+0.1007`** | `-0.2844` | `+0.0229` | `+0.1794` |
| `dolphin3_q25_3b` (`cognitivecomputations/Dolphin3.0-Qwen2.5-3B`) | `CogComp` / **`GQA`** (`NEW_ORG_DERIV_QWEN25`, `freshTok`) | (16,2,128,36) `5.75` | `0559112c` / `eager` | `24/24` (`+8.11`, raw `10`, delim `11`, `✓S`) | `+0.7013`* | `-0.6017` | `+0.1127` | `+0.1076` |
| `falcon3_1b_base` (`tiiuae/Falcon3-1B-Base`) | `TII_UAE` / **`GQA`** (`SAME_ORG_BASE`, `tokOL`) | (8,4,256,18) `3.11` | `3f59a823` / `eager` | `22/24` (`+4.91`, raw `7`, delim `17`, `✓S`) | **`+0.0699`** | `-0.0928` | `+0.0061` | `+0.0949` |
| `fox1_1p6b` (`tensoropera/Fox-1-1.6B`) | `TensorOpera` / **`GQA`** (`UNSEEN_BASE_2024`‡, `tokOL`) | (16,4,128,32) `3.10` | `e8be1ac5` / `eager` | `19/24` (`+4.14`, raw `10`, delim `11`, `✓`) | **`+0.2407`** | `-0.0479` | `+0.0439` | `+0.0328` |
| `gemma2_2b_elm`† (`Efficient-Large-Model/gemma-2-2b-it`) | `NVIDIA_ELM` / **`GQA`** (`NEW_ORG_MIRROR_GEMMA2`, `freshTok`) | (8,4,256,26) `4.87` | `e862e105` / `eager` | `14/24` (`+2.69`, raw `7`, delim `13`, `✗`) | **`-0.0144`** | `+0.0013` | `-0.0146` | `-0.0396` |
| `granite41_3b` (`ibm-granite/granite-4.1-3b`) | `IBM` / **`GQA`** (`SAME_ORG_NEW_GEN_41`, `freshTok`) | (40,8,64,40) `6.34` | `58fa4799` / `eager_fp32_attn` | `24/24` (`+9.32`, raw `23`, delim `0`, `✓SR`) | **`+0.4471`** | `-0.4474` | `+0.1227` | `+0.0938` |
| `granite42_3b` (`ibm-granite/granite-4.2-3b`) | `IBM` / **`GQA`** (`SAME_ORG_NEW_GEN_42`, `freshTok`) | (40,8,64,40) `6.82` | `9e7bbb5b` / `eager_fp32_attn` | `21/24` (`+6.59`, raw `8`, delim `13`, `✓S`) | **`+0.4463`** | `-0.4744` | `+0.1851` | `-0.0620` |
| `minicpm5_1b` (`openbmb/MiniCPM5-1B`) | `OpenBMB` / **`GQA`** (`SAME_ORG_NEW_SCALE`, `tokOL`) | (16,2,128,24) `2.01` | `bca717ce` / `eager` | `20/24` (`+5.56`, raw `9`, delim `11`, `✓`) | **`+0.1113`** | `-0.1369` | `+0.0099` | `+0.0892` |
| `qwen3_1p7b_base` (`Qwen/Qwen3-1.7B-Base`) | `Alibaba` / **`GQA`** (`SAME_ORG_BASE`, `freshTok`) | (16,8,128,28) `3.21` | `0559112c` / `eager` | `23/24` (`+6.16`, raw `14`, delim `8`, `✓S`) | `+0.1442`* | `-0.1276` | `+0.0638` | `+0.2355` |
| `qwen3_4b_it2507` (`Qwen/Qwen3-4B-Instruct-2507`) | `Alibaba` / **`GQA`** (`SAME_ORG_NEW_REV`, `tokOL`) | (32,8,128,36) `7.49` | `0559112c` / `eager` | `23/24` (`+8.33`, raw `8`, delim `11`, `✓S`) | `+0.4127`* | `-0.5089` | `+0.0966` | `-0.0440` |
| `sailor2_1b_chat` (`sail/Sailor2-1B-Chat`) | `Sail_SeaAI` / **`GQA`** (`NEW_ORG_UPCYCLED`, `freshTok`) | (14,2,64,48) `1.84` | `0559112c` / `eager` | `19/24` (`+3.80`, raw `7`, delim `13`, `✓`) | `-0.0174`* | `+0.0084` | `-0.0301` | `-0.0848` |
| `sarashina22_3b_b` (`sbintuitions/sarashina2.2-3b`) | `SBIntuitions` / **`GQA`** (`SAME_ORG_BASE`, `tokOL`) | (16,8,160,32) `6.25` | `c6f77c18` / `eager` | `24/24` (`+6.55`, raw `12`, delim `11`, `✓S`) | **`+0.3161`** | `-0.3234` | `+0.0818` | `+0.0586` |
| `sarvam_1_2b` (`sarvamai/sarvam-1`) | `SarvamAI` / **`GQA`** (`UNSEEN_ORG_2024`, `freshTok`) | (16,8,128,28) `4.70` | `6a31ac74` / `eager` | `18/24` (`+3.23`, raw `9`, delim `10`, `✓`) | **`+0.1036`** | `-0.0299` | `+0.0291` | `+0.0419` |
| `tinyswallow_1p5b` (`SakanaAI/TinySwallow-1.5B`) | `SakanaAI` / **`GQA`** (`SAME_ORG_BASE`‡, `freshTok`) | (12,2,128,28) `2.88` | `0559112c` / `eager_fp32_attn` | `21/24` (`+5.12`, raw `12`, delim `7`, `✓S`) | `+0.0502`* | `-0.0626` | `+0.0144` | `-0.0889` |
| `llmjp3_3p7b_it3` (`llm-jp/llm-jp-3-3.7b-instruct3`) | `NII_LLMJP` / **`MHA`** (`SAME_ORG_NEW_SCALE_37B`, `tokOL`) | (24,24,128,28) `7.05` | `785ba2cb` / `eager` | `19/24` (`+4.29`, raw `8`, delim `12`, `✗`) | **`+0.0099`** | `-0.0004` | `+0.0504` | `-0.0823` |
| `minichat15_3b` (`GeneZC/MiniChat-1.5-3B`) | `GeneZC` / **`MHA`** (`SAME_ORG_PREV_GEN`, `tokOL`) | (24,24,128,24) `5.63` | `16ef6ba6` / `eager` | `1/24` (`-3.56`, raw `0`, delim `17`, `✗`) | **`-0.0018`** | `-0.0008` | `+0.0007` | `-0.0250` |
| `oci_ds_1p3b` (`m-a-p/OpenCodeInterpreter-DS-1.3B`) | `MAP` / **`MHA`** (`NEW_ORG_DERIV_DSC`, `freshTok`) | (16,16,128,24) `2.51` | `292bcb9e` / `eager` | `16/24` (`+2.46`, raw `7`, delim `13`, `✗`) | **`+0.2049`** | `-0.3171` | `-0.0128` | `-0.1611` |
| `opencoder_1p5b_b` (`infly/OpenCoder-1.5B-Base`) | `Infly` / **`MHA`** (`SAME_ORG_BASE`, `tokOL`) | (14,14,160,24) `3.55` | `13f1f509` / `eager` | `21/24` (`+4.49`, raw `13`, delim `5`, `✓S`) | **`+0.0845`** | `-0.1133` | `-0.0368` | `-0.0080` |
| `sailor_4b_chat` (`sail/Sailor-4B-Chat`) | `Sail_SeaAI` / **`MHA`** (`NEW_ORG_DERIV_QWEN15`, `tokOL`) | (20,20,128,40) `7.36` | `0559112c` / `eager` | `22/24` (`+5.38`, raw `8`, delim `9`, `✓S`) | `+0.1764`* | `-0.2329` | `-0.0026` | `+0.0587` |
| `salamandra_2b_b` (`BSC-LT/salamandra-2b`) | `BSC` / **`MHA`** (`SAME_ORG_BASE`, `freshTok`) | (16,16,128,24) `4.20` | `ba35cec2` / `eager` | `22/24` (`+3.92`, raw `7`, delim `12`, `✓`) | **`-0.0127`** | `-0.0093` | `-0.0233` | `+0.1009` |
| `yi_coder_1p5b_b` (`01-ai/Yi-Coder-1.5B`) | `01AI` / **`MHA`** (`SAME_ORG_BASE`, `freshTok`) | (16,16,128,24) `2.75` | `12eb31d8` / `eager` | `20/24` (`+4.43`, raw `10`, delim `9`, `✓`) | **`+0.0895`** | `-0.0789` | `+0.0339` | `-0.0317` |
| *Collapsed cluster `0559112c` mean* | *`7` G1 models → `1` unit* | `—` | *`0559112c`* | *G1 cluster unit* | **`+0.3038`** | `—` | `—` | `—` |
| `bielik_1p5b_ung`† (`cpral/Bielik-1.5B-v3.0-Instruct-ungated`) | **`GQA`** | `—` | `ERR` | `—` | `—` | `—` | `—` | `ERROR` |

*Table 1 Legend:* **`GiB` = static FP16 parameter footprint** (distinct from runtime peak VRAM `3.56–11.67 GiB`). Flags: `✓` passes unchanged `#29` `G1_llr4k` (`≥18/24`, `≥5/8` per genre, `LLR_lse ≥ 2.0`), `S` strict (`≥21/24 & ≥6/8 & ≥4.0`; `13/23` = `11 GQA + 2 MHA`), `R` legacy `#28` `raw_argmax`. `delim` integers and per-genre vectors reside in the deposited full empirical JSON (`omri_paper31_tf4k_freegen36p_empirical.json`), not in abridged summaries. `†` = ungated community mirror of gated institutional release (`bielik_1p5b_ung`† [excluded HTTP 404 on `tokenizer.model`] → SpeakLeash Bielik-1.5B-v3.0-Instruct; `gemma2_2b_elm`† → Google Gemma-2-2B-IT mirror hosted by `Efficient-Large-Model`). Pre-reg roster audit recorded `24/24` distinct `tokenizer_sha256` files; **`23/23`** were runtime-verified among completed `OK` models. Cross-paper `tokOL` denotes `tokenizer_sha256[:12]` overlap with `#28–#30` (`10/23` `tokOL`, `13/23` `freshTok` OK; `10/24` `tokOL`, `14/24` `freshTok` locked). **`bank4k_sha256` collapse (`*` = un-bolded member, NOT an independent unit):** `0559112c`: arch_router_1p5b (GQA), dolphin3_q25_3b (GQA), qwen3_1p7b_base (GQA), qwen3_4b_it2507 (GQA), sailor2_1b_chat (GQA), tinyswallow_1p5b (GQA), sailor_4b_chat (MHA) (G1 cluster mean **`H1 = +0.3038`** across `7` models). `‡` = *Prespec label discrepancy disclosure:* `tinyswallow_1p5b` (`SakanaAI`) carries `SAME_ORG_BASE` alongside `org_in_p28_p30 = false` (inherited candidate-tag artifact; `SakanaAI` was absent from `#28–#30`), whereas `fox1_1p6b` (`TensorOpera`) carries `UNSEEN_BASE_2024` alongside `org_in_p28_p30 = true` (new base architecture from a previously sampled org); boolean flags, not string tags, drive the `9/7` and `10/8` counts.

---

## 3. Primary Full-Rank-4 Confirmatory `Holm(4)` & Gate-Robust Conjunction (`IUT`) Verdicts

### Table 2. Primary Confirmatory Readout (`α_FWER = 0.05`, `G_min = 14`, Sole Key `bank4k_sha256`)

| Hypothesis (`Full-Rank Holm(4)` + `IUT`) | `G` | Mean (nats) | Med / `10%`-Trim (`SD`) | `pos/neg/tie` (sign `p`) | Exact `2^G` `p_2s` | **`p_Holm(4)`** | `BCa 95% CI` | Verdict / **`IUT`** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`H1`**: Static `4K` `2×2` DiD (`36p`, `exp > 0`) | `13` | `+0.235040` | `+0.1113` / `+0.2103` (`0.2149`) | 12/1/0 (`0.003418`) | `4.88e-04` (`4/8192`) | **`—`** | `[+0.1443, +0.3738]` | `UNTESTABLE (G=13 < G_min=14)` / **`UNTESTABLE`** |
| **`H2`**: Static `4K` `pyr_propR − pyr_fixedR` (`36p`, `exp < 0`) | `13` | `-0.235165` | `-0.1369` / `-0.2129` (`0.2117`) | 0/13/0 (`2.44e-04`) | `2.44e-04` (`2/8192`) | **`—`** | `[-0.3661, -0.1437]` | `UNTESTABLE (G=13 < G_min=14)` / **`UNTESTABLE`** |
| **`H3`**: Rollout-16 `4K` `2×2` DiD (*all* `36p`, `exp > 0`) | `13` | `+0.051542` | `+0.0339` / `+0.0474` (`0.0654`) | 11/2/0 (`0.022461`) | `0.010010` (`82/8192`) | **`—`** | `[+0.0217, +0.0910]` | `UNTESTABLE (G=13 < G_min=14)` / **`UNTESTABLE`** |
| **`H4`**: Free-Running `32`-Step oGap DiD (`12p`, `exp > 0`) | `13` | `+0.043062` | `+0.0419` / `+0.0402` (`0.0699`) | 9/4/0 (`0.266846`) | `0.045410` (`372/8192`) | **`—`** | `[+0.0077, +0.0798]` | `UNTESTABLE (G=13 < G_min=14)` / **`UNTESTABLE`** |

*Table 2 Robustness, Conjunction Multiplicity & `LOLO`:* Non-parametric location checks — `H1` Wilcoxon `p = 4.88e-04`, HL `+0.2076`; `H2` Wilcoxon `p = 2.44e-04`, HL `-0.2127`; `H3` Wilcoxon `p = 0.013428`, HL `+0.0439`; `H4` Wilcoxon `p = 0.057373`, HL `+0.0419`. **Composite conjunction (`IUT`) & `Holm(4)` on conjunction maxima:** reported as `—` *by the fail-closed `G_min = 14` rule* (gated `G = 13 < 14`), **not** because raw maxima were uncomputed — un-adjusted `max(p_G1_raw, p_allOK_raw)` values are `H1 = 4.88e-04`, `H2 = 2.44e-04`, `H3 = 0.010010`, **`H4 = 0.478394`** (driven by `all_OK`, meaning `H4` would fail `IUT` even if gated `G ≥ 14`). `BCa 95% CIs` are descriptive. `LOLO` unadjusted diagnostic jackknife: `H1`: `13/13` (max `p = 9.77e-04`); `H2`: `13/13` (max `p = 4.88e-04`); `H3`: `13/13` (max `p = 0.020020`); `H4`: **`4/13`** (max `p = 0.090820`, fragile).

---

## 4. Matched `36p` Stepwise `DiD(s)`, Exploratory `12`-Test Family & `TOST`

### Table 3. Matched Full-`36p` Stepwise `DiD(s)` Decomposition (`s = 0` **≡** `H1`, Zero Prompt-Subset Gap)

| Slice | `G` | Mean `DiD` (nats) | Med (`SD`) | `pos/neg/tie` | Exact `2^G` `p_2s` | `BCa 95% CI` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `s = 0` (all `36p` **≡ `H1`**) | `13` | `+0.235040` | `+0.1113` (`0.2149`) | 12/1/0 | `4.88e-04` | `[+0.1443, +0.3738]` |
| `s = 1..7` (early post-target TF, `36p`) | `13` | `+0.057916` | `+0.0414` (`0.0724`) | 10/3/0 | `0.007324` | `[+0.0254, +0.1022]` |
| `s = 8..15` (late post-target TF, `36p`) | `13` | `+0.023028` | `+0.0133` (`0.0502`) | 10/3/0 | `0.123291` | `[+1.1e-05, +0.0530]` |
| **Paired `(s=1..7) − (s=8..15)` (`36p`)** | `13` | `+0.034888` | `+0.0323` (`0.0434`) | 11/2/0 | `0.014893` | `[+0.0135, +0.0586]` |
| `s = 0..15` (full 16-step mean ≡ `H3`) | `13` | `+0.051542` | `+0.0339` (`0.0654`) | 11/2/0 | `0.010010` | `[+0.0217, +0.0910]` |

*Table 3 Note:* Exploratory / unadjusted slices (`BCa 95% CIs` descriptive). Because `Rollout-16` runs on **all `36/36` static prompts**, `DiD(s=0)` matches `H1` within `4.80e-07` (`max |DiD(s=0) − H1|`). Mean `DiD(s)` per step (`s = 0..15`): `[0.23504, 0.103267, 0.069422, 0.058177, 0.045653, 0.049992, 0.020935, 0.057966, 0.020053, 0.021507, 0.036683, 0.030998, 0.018813, 0.035405, -0.002043, 0.022807]`

### Table 4a. Locked Non-Confirmatory `12`-Test Exploratory Family (`BH-FDR` & `Holm(12)`)

| Exploratory Test (*NON-CONFIRMATORY*) | Units | Est. (nats) | Med / `g` | `pos/neg` or `num/den` | Exact `p_2s` | `q_BH` / `p_Holm(12)` | `95% CI` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `E1`: Static `inv_propR − pyr_propR` | `G=13` | `-0.211048` | `-0.0561` | 4/9/0 | `0.214844` | `0.286458` / `1.000000` | `[-0.6526, -0.0111]` |
| `E2`: Static `inv_fixedR − pyr_fixedR` | `G=13` | `-0.446088` | `-0.2732` | 2/11/0 | `0.013672` | `0.032813` / `0.109375` | `[-0.9265, -0.1777]` |
| `E3a`: Roll16 `pyr_propR − pyr_fixedR` | `G=13` | `-0.059984` | `-0.0380` | 1/12/0 | `4.88e-04` | `0.004395` / `0.005859` | `[-0.0939, -0.0362]` |
| `E3b`: Roll16 `inv_propR − pyr_propR` | `G=13` | `-0.031921` | `-0.0251` | 5/8/0 | `0.366455` | `0.399769` / `1.000000` | `[-0.1109, +0.0118]` |
| `E4`: Static `consensus_0.75 − shared` | `G=13` | `+0.052781` | `+0.0192` | 8/5/0 | `0.206787` | `0.286458` / `1.000000` | `[-0.0006, +0.1607]` |
| `E4f`: Free32 `pyr_propR − pyr_fixedR` | `G=13` | `-0.020513` | `-0.0346` | 3/10/0 | `0.276855` | `0.332227` / `1.000000` | `[-0.0440, +0.0291]` |
| `E5 (PROSE)`: Static DiD (`arXiv 2026-v2`) | `G=13` | `+0.317071` | `+0.2233` | 9/4/0 | `0.003906` | `0.011719` / `0.035156` | `[+0.1638, +0.5997]` |
| `E5 (CODE)`: Static DiD (`GitHub 2026-v2`) | `G=13` | `+0.183621` | `+0.1699` | 12/1/0 | `0.001221` | `0.004883` / `0.012207` | `[+0.1072, +0.2762]` |
| `E5 (JSONLOG)`: Static DiD (`CR/OA 2026-v2`) | `G=13` | `+0.204430` | `+0.0429` | 12/1/0 | `7.32e-04` | `0.004395` / `0.008057` | `[+0.0852, +0.3659]` |
| `E6a`: `GQA − MHA` on `H1` (org-coll.) (*inelig. `<6×6`*) | `12×4` | `+0.200107` | `g=+0.860` | `237/1820` | `0.130220` | `0.223234` / `0.781319` | `[+0.0582, +0.3542]` |
| `E6b`: `GQA − MHA` on `H3` (org-coll.) (*inelig. `<6×6`*) | `12×4` | `+0.065467` | `g=+1.189` | `81/1820` | `0.044505` | `0.089011` / `0.311538` | `[+0.0252, +0.1053]` |
| `E6c`: `GQA − MHA` on `H4` (org-coll.) (*inelig. `<6×6`*) | `12×4` | `-0.002666` | `g=-0.035` | `1730/1820` | `0.950549` | `0.950549` / `1.000000` | `[-0.0705, +0.0626]` |

### Table 4b. Tight `H3` `TOST` & Static/Rollout `E1`/`E3b` Absolute & Exact Paired-Ratio `TOST`

| Contrast | Units | Mean | Bound 1 | Bound 2 | Bound 3 | Tight Paired-Ratio | Wide Paired-Ratio |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`H3`** (`Roll16 36p DiD`, `base=pyr_fixedR`) | `G=13` | `+0.0515` | `±0.025`: `0.913086` (NO) | `±0.05`: `0.532959` (NO) | `±0.10`: `0.012085` (EQ) | `±2%`: `0.933716` (NO) | `±5%`: `0.318237` (NO) |
| **`E1`** (`Static inv−pyr propR`, `base=pyr_propR`) | `G=13` | `-0.2110` | `±0.10`: `0.713257` (NO) | `±0.15`: `0.614868` (NO) | `±0.25`: `0.418945` (NO) | `±5%`: `0.564087` (NO) | `±10%`: `0.194702` (NO) |
| **`E3b`** (`Roll16 inv−pyr propR`, `base=pyr_propR`) | `G=13` | `-0.0319` | `±0.10`: `0.025269` (EQ) | `±0.15`: `0.002563` (EQ) | `±0.25`: `2.44e-04` (EQ) | `±5%`: `0.218140` (NO) | `±10%`: `0.009766` (EQ) |
| **`E6a`** (`GQA−MHA`, `H1`, org-coll.) | `12×4` | `+0.2001` | `±0.15`: `0.625275` (NO) | `±0.25`: `0.345055` (NO) | `—` | `—` | `—` |
| **`E6b`** (`GQA−MHA`, `H3`, org-coll.) | `12×4` | `+0.0655` | `±0.05`: `0.677473` (NO) | `±0.15`: `0.007143` (EQ) | `—` | `—` | `—` |
| **`E6c`** (`GQA−MHA`, `H4`, org-coll.) | `12×4` | `-0.0027` | `±0.05`: `0.136813` (NO) | `±0.15`: `0.003297` (EQ) | `—` | `—` | `—` |

*Table 4 Note (all `TOST` decisions nominal / exploratory, unadjusted):* Exact paired-ratio `D_i ± δB_i` `TOST` incorporates denominator variability through paired cluster-level boundary contrasts (assuming sign symmetry at boundaries). Note: `E3b` `±0.25` `p = 2.44e-04` equals the exact `G = 13` two-sided floor (`2/8192`), and `E1`'s descriptive BCa 95% CI excluding `0` despite exact `p_2s = 0.214844` is a small-sample BCa skew artefact. Plug-in matched cluster-weighted baselines (`static pyr_propR = 3.4251`, `roll16 pyr_fixedR = 1.1826`, `roll16 pyr_propR = 1.1226`, `freegen32 oGap pyr_fixedR = 0.3856`) yield **plug-in relative `TOST` `p_max`**: `H3 ±2%`: `0.922119` (`NO`), `H3 ±5%`: `0.339111` (`NO`); `E1 ±5%`: `0.574707` (`NO`), `E1 ±10%`: `0.212402` (`NO`); `E3b ±5%`: `0.229492` (`NO`), `E3b ±10%`: `0.012817` (`EQ`). On `H3`, `±0.10` (`8.5%` of matched baseline) is a **wide bound**, so nominal equivalence at `±0.10` and a nonzero effect (`p = 0.010010`) are statistically compatible; tight paired-ratio `±5%` (`NO`) is more informative. **Mixed-org & `E6` exchangeability/width warning:** `Sail_SeaAI` spans both attention groups (`sailor2_1b_chat` GQA + `sailor_4b_chat` MHA, following the pre-specified canonical org prefix), so `E6` `12×4` comprises `16` org×group cells across `15` distinct orgs (`all_OK E6a` `13×7` = `20` org×group cells across `19` distinct orgs) — **NOT `16`/`20` independent orgs**. Enumerating all `1,820` (`C(16,4)`) or `220` (`C(12,3)`) assignments is computationally exact, not necessarily inferentially exact under shared organizational/lineage dependence, for both difference tests and shifted-permutation `TOST`. Moreover, **`±0.15` on `E6b`/`E6c` (~`3×` `H3`/`H4` scale) is far too wide to support "no architecture difference" (treat those `EQ` flags as uninformative).** Pure-bank `E6` excluding cross-arm bank collisions (`9×3`, ineligible `<6×6`): `E6a` `+0.2340` (`p = 0.104545`, `TOST ±0.15/±0.25`: `0.718182` (NO) / `0.395455` (NO)), `E6b` `+0.0805` (`p = 0.077273`, `TOST ±0.05/±0.15`: `0.745455` (NO) / `0.068182` (NO)), `E6c` `+0.0323` (`p = 0.522727`, `TOST ±0.05/±0.15`: `0.368182` (NO) / `0.027273` (EQ)). Un-gated `all_OK` org-collapsed `E6a` (`13×7`): `+0.1829` (`p = 0.076303`, `TOST ±0.15/±0.25`: `0.619092` (NO) / `0.248581` (NO)).

---

## 5. Static `4K`, Full-`36p` `Rollout-16` & Free-Running `32`-Step Generation Panels

### Table 5a. Static `s = 0` `4K` (`T = 3968, K = 1004`) Arm Panel (`n = 19` Gated Models [`13` `bank4k` Clusters] × `36` Prompts = `684` Queries; *Pooled Descriptive, Cluster-Unadjusted*)

| Static `s = 0` Arm | Mean `KL` | Med `KL` | Mean `ΔNLL_gold` | Raw Acc | `P_16way > 0.50` | `Ret (kvh)` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| *Full FP16 Cache Ref (`K = T`, gated `n = 19`)* | `0.0000` | `0.0000` | `0.0000` | `46.05%` | `90.20%` | `100.00%` |
| **`pyramid_kv_shared`** | `3.8336` | `3.6867` | `+9.3021` | `0.73%` | `7.16%` | `27.82%` |
| **`inv_pyramid_kv_shared`** | `3.3941` | `3.2691` | `+8.2690` | `2.19%` | `17.11%` | `30.55%` |
| **`pyramid_kv_shared_propR`** | `3.5742` | `3.6241` | `+8.6215` | `1.61%` | `14.18%` | `30.33%` |
| **`inv_pyramid_kv_shared_propR`** | `3.3914` | `3.1729` | `+8.2505` | `1.75%` | `17.69%` | `30.70%` |
| **`shared_layer`** | `3.3929` | `3.2055` | `+8.2610` | `1.90%` | `17.54%` | `30.15%` |
| **`consensus_lam075_w32_avg5`** | `3.4280` | `3.2541` | `+8.3184` | `1.61%` | `16.37%` | `28.73%` |

### Table 5b. Teacher-Forced `Rollout-16` Panel (*Pooled Descriptive, Cluster-Unadjusted, `19×36 = 684` Trajectories, No CIs*; `S(s) = P(τ > s)`)

| Rollout-16 Arm | `KL_s0` (36p) | `KL_roll16` | `KL_early (0:7)` | `KL_late (8:15)` | `ΔDrift` | `TF top-1` | **`RMST(16)`** | `P(τ ≥ 16)` (`surv/N`) | `S(0,4,8,12,15)` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`pyramid_kv_shared`** | `3.8336` | `1.2270` | `1.5717` | `0.8824` | `-0.6893` | `68.84%` | **`1.3158`** | `0.0395` (`27/684`) | `0.3114, 0.0746, 0.0556, 0.0468, 0.0395` |
| **`inv_pyramid_kv_shared`** | `3.3941` | `1.1477` | `1.4792` | `0.8162` | `-0.6630` | `69.32%` | **`1.3056`** | `0.0409` (`28/684`) | `0.3231, 0.0760, 0.0512, 0.0453, 0.0409` |
| **`pyramid_kv_shared_propR`** | `3.5742` | `1.1670` | `1.4861` | `0.8478` | `-0.6384` | `69.36%` | **`1.3830`** | `0.0439` (`30/684`) | `0.3231, 0.0789, 0.0570, 0.0541, 0.0439` |
| **`inv_pyramid_kv_shared_propR`** | `3.3914` | `1.1388` | `1.4702` | `0.8074` | `-0.6628` | `69.54%` | **`1.3699`** | `0.0424` (`29/684`) | `0.3231, 0.0819, 0.0541, 0.0512, 0.0424` |
| **`shared_layer`** | `3.3929` | `1.1208` | `1.4443` | `0.7973` | `-0.6470` | `70.08%` | **`1.3480`** | `0.0424` (`29/684`) | `0.3246, 0.0775, 0.0541, 0.0512, 0.0424` |

### Table 5c. Free-Running `32`-Step Greedy Generation Panel (*Pooled Descriptive, Cluster-Unadjusted, `19×12 = 228` Trajectories, `0` Teacher Forcing; `Full FP16` Row Is a Non-Comparable Self-Identity Baseline*)

| Free-Running Arm (`32` Steps) | Oracle `NLL_full` | `oGap` vs Full | `EM@4` | `EM@8` | `EM@16` | `EM@32` (`hits/N`) | **`RMST(32)`** | `u4g` | `S(0,4,8,16,24,31)` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Full FP16 Self-Greedy (`K = T`, `n = 19`, non-comp. self-id.)* | `0.4687` | `0.0000` | `100.00%`* | `100.00%`* | `100.00%`* | `100.00%`* | `32.0000`* | `0.8447` | `1.0000×6`* |
| **`pyramid_kv_shared`** | `0.8551` | `+0.3863` | `9.21%` | `5.70%` | `4.39%` | `3.95%` (`9/228`) | **`1.8991`** | `0.6878` | `0.2588, 0.0746, 0.0570, 0.0439, 0.0395, 0.0395` |
| **`inv_pyramid_kv_shared`** | `0.8292` | `+0.3605` | `12.28%` | `8.33%` | `6.14%` | `4.39%` (`10/228`) | **`2.4386`** | `0.6904` | `0.2982, 0.1009, 0.0833, 0.0526, 0.0526, 0.0439` |
| **`pyramid_kv_shared_propR`** | `0.8471` | `+0.3783` | `10.09%` | `6.58%` | `5.26%` | `4.39%` (`10/228`) | **`2.1667`** | `0.6984` | `0.2807, 0.0833, 0.0658, 0.0526, 0.0482, 0.0439` |
| **`inv_pyramid_kv_shared_propR`** | `0.8582` | `+0.3895` | `13.16%` | `7.89%` | `6.14%` | `4.39%` (`10/228`) | **`2.4868`** | `0.6968` | `0.2982, 0.1096, 0.0789, 0.0526, 0.0526, 0.0439` |
| **`shared_layer`** | `0.8363` | `+0.3676` | `11.84%` | `7.46%` | `6.58%` | `4.82%` (`11/228`) | **`2.4211`** | `0.7182` | `0.2939, 0.0965, 0.0746, 0.0614, 0.0482, 0.0482` |

*Table 5b/5c Note:* `*` = `Full FP16 Self-Greedy` `EM@k = 100.00%` and `RMST(32) = 32.0000` are **self-identities** (scored against itself). `EM@k` values in Table 5c are computed from exact integer prompt hits (`shared_layer EM@32 = 11/228 = 4.8246% → 4.82%`; averaging per-model rounded decimals in `sensitivity.json` gives `0.048253`, which rounds to `4.83%`). Pooled Kaplan–Meier `RMST` differences (e.g., `~0.5` steps in Table 5c) ignore `bank4k_sha256` clustering and carry no CIs; **do not interpret them inferentially**.

---

## 6. Sensitivity Strata (`E7`), Limitations & 1-Click Verification

### Table 6. Pre-Registered `E7` Sensitivity Strata (*Strictly Non-Confirmatory Reference; `reject_holm4 = False` Preserved*)

| Sensitivity Stratum (`E7`) | `G` (`≥14`?) | `H1` (`p_Holm4`) | `H2` (`p_Holm4`) | `H3` (`p_Holm4`) | `H4` (`p_Holm4`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `all_OK_bank4k_collapsed` | `17` (`yes`) | `+0.1914` (`6.41e-04`) | `-0.1985` (`3.05e-04`) | `+0.0408` (`0.018677`) | `+0.0148` (`0.478394`) |
| `G1_llr_strict_bank4k_collapsed` | `8` (`NO (inelig.)`) | `+0.3221` (`—`) | `-0.3510` (`—`) | `+0.0737` (`—`) | `+0.0431` (`—`) |
| `legacy_p28_raw_argmax_bank4k_collapsed` | `2` (`NO (inelig.)`) | `+0.2739` (`—`) | `-0.3659` (`—`) | `+0.0728` (`—`) | `+0.1366` (`—`) |
| `no_p28_p30_tok12_overlap_G1_bank4k` | `8` (`NO (inelig.)`) | `+0.2686` (`—`) | `-0.2783` (`—`) | `+0.0694` (`—`) | `+0.0389` (`—`) |
| `no_p28_p30_shared_bank_vocab_G1_bank4k` | `7` (`NO (inelig.)`) | `+0.2756` (`—`) | `-0.2901` (`—`) | `+0.0735` (`—`) | `+0.0384` (`—`) |
| `new_org_vs_p28_p30_G1_bank4k` | `3` (`NO (inelig.)`) | `+0.1728` (`—`) | `-0.2080` (`—`) | `+0.0302` (`—`) | `+0.0721` (`—`) |
| `G1_llr4k_canonical_org_collapsed` | `15` (`yes`) | `+0.2449` (`3.66e-04`) | `-0.2397` (`2.44e-04`) | `+0.0458` (`0.014893`) | `+0.0307` (`0.095276`) |
| `G1_llr4k_base_lineage_collapsed` | `17` (`yes`) | `+0.2398` (`1.83e-04`) | `-0.2416` (`1.22e-04`) | `+0.0448` (`0.009949`) | `+0.0435` (`0.052765`) |

### Limitations & Reproducibility
1. **Pre-GPU Foreseeability of `G = 13 < G_min = 14` (Design Defect):** Because `bank4k_sha256` is deterministic from tokenizer + corpus, the 7-way Qwen-BPE-compatible collapse (`0559112c`) **could have been detected before minting `10.5281/zenodo.25739077`** (the candidate audit recorded `tokenizer_sha256` collisions rather than `bank4k_sha256`), capping attainable `G_max = 18` even if all `24` passed. Future pre-registrations must compute `bank4k_sha256` pre-DOI and size cohorts against collapsed unique banks so `G_min` and power targets remain attainable.
2. **Lineage, Community Mirrors & Observational Scope:** Zero exact `model_id` overlap with `#28/#29/#30` or `#29` pilot (note: distinct `model_id` does not guarantee distinct underlying weights for mirrors). Locked `24`: `10` `new_org` models across `8` distinct orgs and `14` fresh `tok12` hashes (`10` `tokOL`); completed `23 OK`: `9` `new_org` models across `7` distinct orgs and `13` fresh `tok12` hashes (`10` `tokOL`). Several derivatives (`arch_router_1p5b`, `dolphin3_l32_3b`, `dolphin3_q25_3b`, `tinyswallow_1p5b`, `oci_ds_1p3b`) share base architectures, and `tinyswallow_1p5b` / `fox1_1p6b` carry the prespec tag discrepancy disclosed in Table 1. Two entries (`bielik_1p5b_ung`† [excluded 404], `gemma2_2b_elm`†) are disclosed ungated community mirrors of gated institutional releases. `GQA − MHA` (`E6`) contrasts remain observational, mixed-org (`Sail_SeaAI`), low-power, and depend on exchangeability for shifted-permutation `TOST`.
3. **Free-Running Scope, Selection Bias & Per-Prompt Archival:** Free-running `32`-step trajectories eliminate teacher forcing and are scored fairly by the full-cache model's oracle surprisal (`NLL_full(y_arm)`), yet remain greedy decoding (`T = 3968`, `max_total_len ≤ 4096`, `0` RoPE extrapolation) rather than sampled multi-hundred-token tasks. Strong gate-outcome correlations (`ρ(LLR, H1) = +0.6937`, `ρ(LLR, H3) = +0.7125`) are associated (non-causally) with larger gated `G = 13` estimates vs `all_OK` (`G = 17`, itself conditioned on completing `OK` `23/24`), and **`H4` is inconclusive/fragile (NS on `all_OK`)** (`p_Holm = 0.478394`, `LOLO 4/13`). `Table 6` strata carry no cross-stratum multiplicity adjustment. `#30` reference metrics (`H3 p_Holm = 0.1058`, within-bank max `0.7878`) reside in the `#30` deposit (`10.5281/zenodo.25736210`). Full per-prompt `static_kl`, `roll16_kl`, `roll16_tau`, and `freegen32` metrics are archived directly in `omri_paper31_tf4k_freegen36p_empirical.json`.
4. **1-Click Pure-NumPy Verifier (`0` GPU, `0` Internet):** Run `python verify_paper31_numbers.py` (`SHA-256: ff611e119b3bc403ba90bd26d69c9710509f65628d9df4f6a6890a56b29494bc`) in the Zenodo deposit directory to check digests, LF-only `pip_freeze.txt`, timestamps, `s=0 ≡ H1` (within `4.8e-07`), exact `2^G` sign-flip + `Holm(4)` (gated & `all_OK`), `Holm(4)` across raw conjunction maxima, exact `E6a/b/c` permutations, and `TOST`. Zero edits to `omri/` (`OMRI v1.3.2`, `10.5281/zenodo.25680366`).

---

*Self-deposited Standalone Preprint `#31` manuscript for CERN Zenodo (`CC-BY-4.0` paper/data; frozen `OMRI v1.3.2` `Apache-2.0` software).*

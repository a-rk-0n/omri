# OMRI Preprint #28 (`OMRI-TEMPLATE-FREE-GQA-LONGCTX`): Externally Pre-Registered Template-Free Multi-Genre `4K` Long-Context & Scale-Restricted `GQA` vs `MHA` Evaluation of the `2×2` PyramidKV `(Direction × Split)` DiD Using Frozen `OMRI v1.3.2`

**Author:** Mike Mantush (ORCID: [`0009-0004-8539-6661`](https://orcid.org/0009-0004-8539-6661)), Arkon Research  
**Frozen Software Under Test:** `OMRI v1.3.2` ([`10.5281/zenodo.25680366`](https://doi.org/10.5281/zenodo.25680366), `omri_bundle_sha256: 6ae4ae04320cac82e6728fcf950c069e65eb3b5ea5739fb77c3e6e67b3d5a724`, **`0` modifications to `omri/` package code**; `Apache-2.0` software, `CC-BY-4.0` paper/data)  
**External Pre-Registration DOI (Published *Strictly Before* Any GPU Forward Pass):** [`10.5281/zenodo.25709684`](https://doi.org/10.5281/zenodo.25709684) (Concept [`10.5281/zenodo.25709683`](https://doi.org/10.5281/zenodo.25709683), UTC **`2026-12-28T07:48:49Z`**, `prespec SHA-256: 068754203a3bf54bc4ef5fddedc95ca6067920d3a4a65afa6b74fb938c49b4eb`, **`prereg_timestamp_violations = 0`**, `min_shard_launch_utc = 2026-12-28T07:54:20Z` [`+331 s` post-DOI])  
**Prior Studies Addressed:** Preprint `#25` ([`10.5281/zenodo.25673298`](https://doi.org/10.5281/zenodo.25673298)), Preprint `#26` ([`10.5281/zenodo.25680401`](https://doi.org/10.5281/zenodo.25680401)), & Preprint `#27` ([`10.5281/zenodo.25703367`](https://doi.org/10.5281/zenodo.25703367))  
**Motto:** *`Science ≈ Result(Criticism) | Honesty, Reproducibility, Openness`*

> **Publication Status Disclosure:** Self-deposited CERN Zenodo scientific preprint; **not** peer-reviewed by an academic journal or conference. Multi-model LLM consilium reviews document internal methodological/arithmetic audits only. **`22` scale-restricted `[1.0B–4.5B]` pure-Transformer RoPE checkpoints (`10 MHA + 12 GQA`, observed FP16 parameter footprint `2.38–8.06 GiB` across `OK` models; `21` distinct `bank4k_sha256` prompt-bank clusters because Alibaba's `qwen3_4b` and `qwen15_4b` produce identical `4K` prompt token-ID hash `f0c9b876`)** were attempted on homogeneous free-tier Google Colab **`1× Tesla T4 (sm_75, NO FlashAttention-2)`** containers (`21/22` `OK` [`9 MHA + 12 GQA`, all `21/21` on unmodified `FP16 eager` observer backend, covering `21/21` locked `bank4k_sha256` clusters and `18/18` [`10 GQA × 8 MHA`] pure `1:1` `H2` models; `1` unplanned Colab T4 runtime attrition on `Alibaba` `MHA` pair member `Qwen/Qwen1.5-4B-Chat` logged without post-hoc replacement]; `torch 2.14.1+cu130`, `CUDA 13.0`, pinned `transformers 5.20.2`, **`1` shared `pip_freeze_sha256` `9e479317161d6cfa...`**, **`0` layers / `0 B` CPU offload**, **`trust_remote_code = False`**).

---

## Abstract

Preprints `#25`–`#27` detected a positive `2×2` PyramidKV `(Direction × Split)` interaction DiD (`+0.69` to `+0.76` nats) at `T = 1536, K = 502`, leaving open: (i) high `13`-gram Jaccard overlap (`0.96–0.98`) across `4`-shot formatted archival-ledger prompts, (ii) restriction to `T = 1536`, and (iii) absence of a pre-registered `GQA` (`H_kv < H_q`) vs `MHA` (`H_kv = H_q`) comparison. We execute an externally pre-registered (`10.5281/zenodo.25709684`, `0` timestamp violations) static (`s = 0`) evaluation using **strictly frozen unmodified `OMRI v1.3.2`** (`10.5281/zenodo.25680366`) across `22` locked `[1.0B–4.5B]` pure-Transformer RoPE models (`10 MHA + 12 GQA`, `max_position_embeddings ≥ 4096`, `0` RoPE extrapolation; `21/22` `OK` [`9 MHA + 12 GQA`] and `1` unplanned Colab T4 runtime attrition on `qwen15_4b`, leaving `21/21` `bank4k_sha256` clusters and `18/18` [`10 GQA + 8 MHA`] pure `H2` models intact).

1. **Primary Confirmatory `Holm(2)` Outcome — Fail-Closed `0/2` Rejections (Confirmatory Non-Evaluability Due to Unpiloted Zero-Shot Gate; Zero Post-Hoc Gate Moving):** Prompts span three template-free zero-shot raw-ICL genres (`12/genre = 36` eval prompts per regime, plus `8/genre = 24` disjoint `G1_tf4k` retrieval-gate prompts at `T = 3968`, `seed = 20280028`): **`PROSE`** (`Salesforce/wikitext` `wikitext-2-raw-v1` `test/0.parquet`, `SHA-256: 5f1bea067869d048...`), **`CODE`** (8 languages), and **`JSONLOG`** (nested JSON & logs), yielding `0.0000` word `13`-gram Jaccard against `#22–#27`'s ledger prompts and pairwise within-bank mean `0.00125` (`max = 0.0234`). However, transferring `#22–#27`'s `4`-shot-calibrated exact first-token `argmax` threshold (`≥ 15/24` overall & `≥ 4/8` per genre) unchanged to unformatted zero-shot raw continuations at `T = 3968` caused `20/21` `OK` models to fail `G1_tf4k` (`JSONLOG` mean `2.333/8`, `PROSE` `3.0/8`, `CODE` `4.286/8`; median total `11.0/24`). Enforcing locked evaluability floors fail-closed (`G_min = 14` for `H1`; `≥ 6 × 6` `G1_tf4k`-passing pure models for `H2`), **both confirmatory hypotheses (`H1` at `G = 1`; `H2` at `0 × 0`) are formally `UNTESTABLE` (`0/2` confirmatory rejections)**. Crucially, the sole `G1_tf4k`-passing checkpoint (`phi4_mini`, `16/24`) yields a **negative** `4K` DiD (`-0.5455` nats; cf. `hunyuan_4b` `-0.5162`), so exploratory full-cohort positive means below must **not** be read as confirmatory evidence or as holding uniformly among high-retrieval models.
2. **Pre-Specified Un-Gated Full-Cohort `E6a` (`G = 21`) & Exploratory Length/Budget Extensions (`E1`, `E2`) (*Strictly Non-Confirmatory*):** Across all `21` `OK` checkpoints (`G = 21` `bank4k_sha256` clusters; association between `G1_tf4k` hit count and `4K` DiD is weak and uncertain: `Spearman ρ = 0.201`, `p = 0.379872`):
   - *Pre-Specified `E6a` `Long-4K` (`T = 3968, K = 1004 [25.30%]`, `G = 21`):* mean **`+0.235541` nats** (median `+0.2812`, `SD = 0.3935`, `d_z = 0.599`, `17/4/0`, unadjusted exact `2^21` `p_2s = 0.013492` [`28,294/2,097,152`], post-hoc `11`-test multiplicity reference `q_BH = 0.029682` / step-down `p_Holm(11) = 0.096794`, exact binomial sign `p = 0.007197`, seeded `BCa 95% CI [+0.0614, +0.3913]`). Descriptively (Table 4b), `[inv_propR − pyr_propR] − [inv_fixedR − pyr_fixedR] = (-0.015213) − (-0.250754) = +0.235541` nats: `inv − pyr` is near zero under `propR` (`-0.0152`, `p = 0.791860`) and negative (non-significant) under `fixedR` (`-0.2508`, `p = 0.074350`), while `pyr_propR − pyr_fixedR = -0.3317` nats (`2/19/0`, `p = 1.59e-04`).
   - *Exploratory `all_OK` Approximate Iso-Ratio Scaling (`E1`) & `#25–#27`-Budget Contrast (`E2`, `G = 21`):* paired `ΔDiD(4K_1004 [25.30%] − 1.5K_388 [25.26%])` (`E1a`) = **`+0.004223` nats** (`9/12/0`, `p_2s = 0.954701`; descriptive bootstrap `90% CI [-0.1114, +0.1245]`, post-hoc outcome-SD-anchored shifted sign-flip TOST excludes shifts `≥ 0.15` nats [`p_TOST = 0.031357`] but not `±0.10` nats [`p_TOST = 0.103193`]). Standalone `1.5K K = 388` DiD (`E1b`) = `+0.231318` nats (`p_2s = 0.001002`, post-hoc `p_Holm(11) = 0.010023`). Standalone `1.5K K = 502 [32.68%]` DiD (`E2b`) = `+0.355192` nats (`19/2/0`, `p_2s = 2.13e-04`, post-hoc `p_Holm(11) = 0.002339`; paired `4K_1004 − 1.5K_502 = -0.119651`, `p_2s = 0.107909`) — descriptively `46.7%–51.5%` of `#25–#27`'s `+0.69` to `+0.76` nats (consistent with cross-study sensitivity to prompt templating, cohort composition, and gating rather than an isolated causal contrast).
3. **Exploratory `all_OK` Genre (`E3`) & Scale-Restricted Observational `GQA − MHA` (`E5`):** Per-genre `4K` DiD means are `CODE` `+0.3094` (`18/3/0`, `p_2s = 0.006721`, `p_sign = 0.001490`), `JSONLOG` `+0.2141` (`15/6/0`, `p_2s = 0.012099`, binomial sign `p_sign = 0.078354 > 0.05`), and `PROSE` `+0.1832` (`13/8/0`, `p_2s = 0.215083`). Across `10 GQA × 8 MHA` pure `1:1` models on `all_OK`, `GQA − MHA` at `4K` is **`+0.145677` nats** (`Hedges g = 0.380`, exact $\binom{18}{10}$ perm `p_2s = 0.413296` [`18,085/43,758`], `Boot 95% CI [-0.1837, +0.4474]`, size-stratified contrast applied exploratorily to `all_OK` `p = 0.246726`) — **`INCONCLUSIVE — EQUIVALENCE NOT ESTABLISHED`** (`10 × 8` power `≈ 0.47` [`Holm(2)`] / `0.49` [unadjusted] at `d = 1.0`).

---

## 1. Pre-Registration Governance, Exact Registration Boundaries & Zero-Shot Gate Failure Analysis

- **Outcome-Blind Pre-GPU Pipeline (`0` Amendments, `0` Timestamp Violations):** Prior to locking `omri_paper28_prespec.json` and minting `10.5281/zenodo.25709684` (`2026-12-28T07:48:49Z`), an outcome-blind Colab `VARIANT_CPU` tokenizer/config & `WikiText-2` `13`-gram shingle audit (`0` weight bytes, `0` forward passes; `pregpu_cpu_compat_audit_sha256: 2bc0215bdf04dafbda08a018fe08ad9b4d6950862a556f494d841cb7756976b9`) screened `35` open checkpoints (`33` `fits_4096_strictly == True`) ahead of a `9`-model Design Consilium (`9/9 OK`). Incorporating all consensus revisions, we: (1) locked **`Holm(2) = {H1, H2}`**, (2) added approximate iso-ratio `K = 388` (`25.26%`) at `T = 1536` alongside `K = 502` (`32.68%`), (3) pruned `11` within-org / shared-bank duplicates pre-lock (`33 → 22`), and (4) locked **`bank4k_sha256`** as the **sole primary clustering key** while excluding cross-architecture organizations `Microsoft` & `Alibaba` from `H2` so the `18` pure `H2` models (`8 MHA + 10 GQA`) have a strict **distinct-identifier `1`-to-`1` bijection** (`18` distinct `model_id`s, `18` distinct `bank4k_sha256`s, `18` distinct `tokenizer_sha256`s, and `18` distinct `canonical_org`s).
- **Transparent Registration-Boundary Audit (`prespec_exploratory_manifest_locked` vs Post-Gate-Attrition `all_OK` Extensions):** In the locked pre-GPU manifest (`sens.prespec_exploratory_manifest_locked`), **`E6`** explicitly pre-specified **un-gated `all_OK` `H1`** (`E6a`), `canonical_org` collapse (`E6b`, cluster-mean averaging identical to primary `H1` aggregation), `tokenizer_sha256` collapse (`E6c`), borderline `≥ 12/24` sensitivity (`E6d`), `LOLO`, and exact binomial sign tests; whereas `E1–E5` were originally specified on `G1_tf4k`-passing clusters (`G = 1` [`phi4_mini`], where `E1` `G1`-only `Δ = -0.439125` nats is non-inferential). Because `20/21` models failed `G1_tf4k`, evaluating `E1–E5` on the `E6` un-gated `all_OK` cohort (`G = 21` / `10 × 8`), adding standalone `1.5K` against-zero tests (`E1b`, `E2b`), reporting an `11`-test `BH-FDR` / step-down `Holm(11)` reference, computing post-hoc `TOST` bounds (`±0.10, ±0.15, ±0.25` nats, anchored at `~0.25–0.64×` `E6a`'s observed `SD = 0.3935`), and running `11 × 9` `Microsoft`-included and continuous `GiB`-adjusted OLS checks are **transparent post-gate-attrition exploratory extensions** (explicitly tagged in Tables 3a, 3b, and 5b). Paired sign-flip tests assume cluster independence and null symmetry; two-sample permutations test exact label exchangeability on observed checkpoints (without removing observational architecture confounding).
- **Zero-Shot Gate Failure & Contamination Caveat:** Removing `4`-shot ledger headers eliminated `13`-gram shingle overlap with `#22–#27`'s ledger text (`0.0000` intersection across word `13`-grams; note this measures zero `13`-gram overlap with prior OMRI ledgers, *not* pretraining decontamination — `WikiText-2` test is widely present in LLM pretraining corpora). Without few-shot format demonstrations or chat templates (`trust_remote_code = False`), transferring a `15/24 & 4/8` exact first-token `argmax` threshold unpiloted to zero-shot continuations caused `20/21` models to fail `G1_tf4k` (`JSONLOG` `7/21` models `≥ 4/8`, `PROSE` `5/21`, `CODE` `15/21`), potentially attributable to formatting/delimiter token competition (a hypothesis to verify by logging top-`k` non-target argmax tokens in future pilots).
- **Pre-GPU Step-Down `Holm(2)` Monte Carlo Power Table (`2,500` outer draws, `MC SE ≈ 0.01`, from `sens.prespec_monte_carlo_holm2_power_table`):**

| `G_H1` (`bank4k_sha256`) | `H2` Pure (`#GQA × #MHA`) | Exact `H2` Perms | `H1` Power (`d=0.75`, `Holm(2)`) | `H1` Power (`d=0.90`, `Holm(2)`) | `H2` Power (`d=1.0`, `Holm(2)` / raw) | `H2` Power (`d=1.3`, `Holm(2)`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `21` | `10x8` | `43,758` | `0.85` | `0.96` | `0.47` / `0.49` | `0.72` |
| `19` | `9x8` | `24,310` | `0.80` | `0.93` | `0.44` / `0.47` | `0.68` |
| `17` | `8x7` | `6,435` | `0.75` | `0.90` | `0.40` / `0.43` | `0.62` |
| `15` | `7x6` | `1,716` | `0.66` | `0.86` | `0.32` / `0.37` | `0.54` |
| `14` | `6x6` | `924` | `0.64` | `0.82` | `0.27` / `0.32` | `0.48` |

- **Exact Static (`s = 0`) Equation (`OMRI v1.3.2` Frozen):** `DiD(K) = [KL_full(inv_pyramid_kv_shared_propR_K) - KL_full(pyramid_kv_shared_propR_K)] - [KL_full(inv_pyramid_kv_shared_K) - KL_full(pyramid_kv_shared_K)] (static s=0, FP64 full-vocab KL(P_full || Q_arm) with no epsilon, unweighted mean across 36 prompts = 12/genre)` (`s = 0`: single query forward pass over compressed prefill cache with zero rollout steps).
- **Provenance Digests (`SHA-256`):** `prespec = 068754203a3bf54bc4ef5fddedc95ca6067920d3a4a65afa6b74fb938c49b4eb` · `prereg_doi = 10.5281/zenodo.25709684` · `pregpu_cpu_audit = 2bc0215bdf04dafbda08a018fe08ad9b4d6950862a556f494d841cb7756976b9` · `design_consilium = 1403c312c7d3496e19f98f1d8b9da31296ffe9d7715a0328262ba2eeed55d390` · `wikitext2_parquet = 5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91` · `empirical = 1bd466f4b19160b221ced468d7140319ddfe329603c7914a8c9c4a9e6735b8ee` · `sensitivity = 220cf2d0321a0ea9b1ab291eff680f586ad5045f665d6b525774aa1bbaab3595` · `verifier_py = 1a96ec23b934fe22744a547c3554c156183471ea2a88f749bb6ea081d2057580` · `omri_bundle = 6ae4ae04320cac82e6728fcf950c069e65eb3b5ea5739fb77c3e6e67b3d5a724` · `pip_freeze_lines = 9e479317161d6cfa66c28c165fa44b63d8c33028a974159cbccb570021b49e9d` · `pip_freeze_file = 18835d2b625aff86eeb07502e4bf7c5a9bff442d726fddfb5fbbea9d78358ae1`

---

## 2. Locked `22`-Model Scale-Restricted `[1.0B–4.5B]` Observational Cohort (`10 MHA + 12 GQA`)

### Table 1. Pre-Reg Roster, Cluster Hashes, Zero-Shot `G1_tf4k` (`PROSE/CODE/JSONLOG /8`) & Multi-Regime `2×2` DiD

| `family_id` (`model_id`) | Org / Group (`H2` Role) | (`H_q`,`H_kv`,`D`,`L`) `GiB` | `bank4k_sha256[:8]` / `tok[:8]` | `shard_launch_utc` (`be`) | `G1_tf4k` (`P/C/J`) | `4K DiD(1004)` | `1.5K DiD(388)` / `(502)` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `danube3_4b` (`h2oai/h2o-danube3-4b-chat`) | `H2Oai` / **`GQA`** (`Pure`) | (32,8,120,24) `7.38` | `f796fd68` / `4c03fed1` | `2026-12-28T07:55:54Z` (`eager`) | 12/24 (3/5/4 `~`) | **`+0.3787`** | `+0.8258` / `+0.4528` |
| `exaone40_1p2b` (`LGAI-EXAONE/EXAONE-4.0-1.2B`) | `LGAI` / **`GQA`** (`Pure`) | (32,8,64,30) `2.38` | `4d6430b8` / `523b1103` | `2026-12-28T07:56:10Z` (`eager`) | 5/24 (2/1/2 `✗`) | **`+0.2909`** | `+0.0280` / `+0.2298` |
| `falcon3_3b` (`tiiuae/Falcon3-3B-Instruct`) | `TII_UAE` / **`GQA`** (`Pure`) | (12,4,256,22) `6.01` | `d15ec162` / `96c1b627` | `2026-12-28T08:13:09Z` (`eager`) | 11/24 (3/7/1 `✗`) | **`+0.5163`** | `+0.8799` / `+0.9206` |
| `glm_edge_4b` (`THUDM/glm-edge-4b-chat`) | `ZhipuAI` / **`GQA`** (`Pure`) | (24,6,128,40) `8.06` | `1330a8fd` / `f78a0fcf` | `2026-12-28T08:11:00Z` (`eager`) | 11/24 (3/7/1 `✗`) | **`+0.4117`** | `+0.5286` / `+0.6502` |
| `granite33_2b` (`ibm-granite/granite-3.3-2b-instruct`) | `IBM` / **`GQA`** (`Pure`) | (32,8,64,40) `4.72` | `247066b6` / `91168e93` | `2026-12-28T08:11:20Z` (`eager`) | 9/24 (4/4/1 `✗`) | **`+0.6096`** | `+0.0775` / `+0.3555` |
| `hunyuan_4b` (`tencent/Hunyuan-4B-Instruct`) | `Tencent` / **`GQA`** (`Pure`) | (32,8,128,36) `7.86` | `a8a7817a` / `74186d78` | `2026-12-28T08:24:00Z` (`eager`) | 6/24 (3/3/0 `✗`) | **`-0.5162`** | `-0.0890` / `+0.0687` |
| `llama32_3b` (`unsloth/Llama-3.2-3B-Instruct`) | `Meta` / **`GQA`** (`Pure`) | (24,8,128,28) `5.98` | `202b2567` / `6b9e4e7f` | `2026-12-28T08:26:30Z` (`eager`) | 11/24 (3/5/3 `✗`) | **`+0.2999`** | `+0.2794` / `+0.5758` |
| `phi4_mini` (`microsoft/Phi-4-mini-instruct`) | `Microsoft` / **`GQA`** (`Pair`) | (24,8,128,32) `7.14` | `0827f79f` / `382cc235` | `2026-12-28T08:03:19Z` (`eager`) | 16/24 (5/6/5 `✓`) | **`-0.5455`** | `-0.1064` / `+0.0077` |
| `pleias_3b` (`PleIAs/Pleias-3b-Preview`) | `PleIAs` / **`GQA`** (`Pure`) | (32,8,96,22) `5.98` | `54b50bc5` / `87f9b6db` | `2026-12-28T08:27:52Z` (`eager`) | 7/24 (2/3/2 `✗`) | **`+0.1950`** | `+0.0546` / `+0.0740` |
| `qwen3_4b` (`Qwen/Qwen3-4B`) | `Alibaba` / **`GQA`** (`Pair`) | (32,8,128,36) `7.49` | `f0c9b876` / `aeb13307` | `2026-12-28T08:05:32Z` (`eager`) | 11/24 (3/4/4 `✗`) | **`+0.7338`** | `+0.5001` / `+0.6262` |
| `sarashina22_3b` (`sbintuitions/sarashina2.2-3b-instruct-v0.1`) | `SBIntuitions` / **`GQA`** (`Pure`) | (16,8,160,32) `6.25` | `b5a802b2` / `00829302` | `2026-12-28T08:21:48Z` (`eager`) | 13/24 (5/4/4 `~`) | **`+0.9350`** | `+0.1975` / `+0.8642` |
| `to_fox1_1p6b` (`tensoropera/Fox-1-1.6B-Instruct-v0.1`) | `TensorOpera` / **`GQA`** (`Pure`) | (16,4,128,32) `3.10` | `76dbd020` / `c15eb04b` | `2026-12-28T08:32:32Z` (`eager`) | 11/24 (3/7/1 `✗`) | **`+0.0525`** | `+0.0752` / `-0.0816` |
| `ds_coder_1p3b` (`deepseek-ai/deepseek-coder-1.3b-instruct`) | `DeepSeek` / **`MHA`** (`Pure`) | (16,16,128,24) `2.51` | `2fecab54` / `ef48ebdc` | `2026-12-28T07:54:21Z` (`eager`) | 4/24 (2/2/0 `✗`) | **`+0.2812`** | `+0.0907` / `+0.0727` |
| `llmjp3_3p7b` (`llm-jp/llm-jp-3-3.7b-instruct`) | `NII_LLMJP` / **`MHA`** (`Pure`) | (24,24,128,28) `7.05` | `12771f32` / `d0fcf4e1` | `2026-12-28T07:55:07Z` (`eager`) | 11/24 (3/6/2 `✗`) | **`+0.0372`** | `-0.0432` / `+0.4331` |
| `mellum_4b_py` (`JetBrains/Mellum-4b-sft-python`) | `JetBrains` / **`MHA`** (`Pure`) | (24,24,128,30) `7.49` | `1a19a5e4` / `9fa1151b` | `2026-12-28T08:10:33Z` (`eager`) | 6/24 (1/3/2 `✗`) | **`-0.3037`** | `-0.1105` / `-0.3160` |
| `minichat_3b` (`GeneZC/MiniChat-3B`) | `GeneZC` / **`MHA`** (`Pure`) | (24,24,128,24) `5.63` | `354bfc5d` / `ae87c0db` | `2026-12-28T08:09:38Z` (`eager`) | 0/24 (0/0/0 `✗`) | **`+0.0003`** | `+0.0004` / `+0.0004` |
| `olmo2_1b` (`allenai/OLMo-2-0425-1B-Instruct`) | `AI2` / **`MHA`** (`Pure`) | (16,16,128,16) `2.77` | `31ad5a66` / `73fd5254` | `2026-12-28T07:54:28Z` (`eager`) | 14/24 (6/5/3 `~`) | **`+0.5941`** | `+0.9820` / `+1.4218` |
| `phi35_mini` (`microsoft/Phi-3.5-mini-instruct`) | `Microsoft` / **`MHA`** (`Pair`) | (32,32,96,32) `7.12` | `982069ad` / `9e2ae3d6` | `2026-12-28T08:34:19Z` (`eager`) | 14/24 (5/5/4 `~`) | **`+0.2114`** | `+0.2122` / `+0.3411` |
| `salamandra_2b` (`BSC-LT/salamandra-2b-instruct`) | `BSC` / **`MHA`** (`Pure`) | (16,16,128,24) `4.20` | `bbb25a4b` / `139de51e` | `2026-12-28T08:07:29Z` (`eager`) | 12/24 (3/5/4 `~`) | **`+0.0411`** | `+0.1760` / `+0.3549` |
| `smollm2_1p7b` (`HuggingFaceTB/SmolLM2-1.7B-Instruct`) | `HuggingFaceTB` / **`MHA`** (`Pure`) | (32,32,64,24) `3.19` | `6682b576` / `9ca9acdd` | `2026-12-28T08:06:22Z` (`eager`) | 8/24 (2/4/2 `✗`) | **`+0.7389`** | `+0.1744` / `+0.1925` |
| `stablelm2_1p6b` (`stabilityai/stablelm-2-1_6b-chat`) | `StabilityAI` / **`MHA`** (`Pure`) | (32,32,64,24) `3.06` | `acca3ea4` / `631fbd6e` | `2026-12-28T07:54:20Z` (`eager`) | 10/24 (2/4/4 `✗`) | **`-0.0158`** | `+0.1244` / `+0.2145` |
| `qwen15_4b` (`Qwen/Qwen1.5-4B-Chat`) | `Alibaba` / `MHA` (`Pair`) | (20,20,128,40) `7.36*` | `f0c9b876*` / `f7c9b2db*` | `—` (`ERROR`) | — | — | `Colab T4 dirty-VRAM OOM + VM preemption + GPU quota cooldown (0 post-hoc replacement)` |

*Table 1 Legend & Provenance Notes:* Gate markers: **`✓`** passes primary `G1_tf4k` (`≥ 15/24` overall **and** `≥ 4/8` per genre); **`~`** fails primary `G1_tf4k` (e.g., `danube3_4b` `12/24` with `PROSE = 3/8 < 4/8`) but passes pre-specified borderline sensitivity (`≥ 12/24` overall **and** `≥ 3/8` per genre); **`✗`** below borderline. `H2 Role = Pure` denotes the `18` strictly architecture-pure models (`8 MHA + 10 GQA`, `18/18` `OK`); `Pair` denotes the `2` pre-excluded cross-architecture organizational pairs (`Microsoft`: `phi4_mini` vs `phi35_mini`; `Alibaba`: `qwen3_4b` vs `qwen15_4b`). Why `22` locked models map to `21` `bank4k_sha256` clusters: although `qwen3_4b` (`tok = aeb13307...`) and `qwen15_4b` (`tok = f7c9b2db...*`, from `models_excl_or_err[0].pregpu_prespec_audit`) have distinct `tokenizer.json` file digests, their shared Qwen BPE vocabulary produces the identical token-ID tensor across all `36` `4K` evaluation prompts (`pregpu_bank4k_sha256 = f0c9b876...*`), so both would have collapsed into one `H1` cluster even without `qwen15_4b`'s Colab T4 attrition (`ERROR`, logged during the post-DOI run window without replacement). Across the `21` `OK` checkpoints, both `bank4k_sha256` (`E6a`) and `tokenizer_sha256` (`E6c`) have `21` distinct hashes (`1`-to-`1` with the `21` `OK` models), so `E6a` and `E6c` share the exact same `21`-value multiset and identical permutation-invariant `BCa 95% CI`. Runtime invariants: `unique_gpu_uuids_among_ok = 21`, `all_bank4k_sha256_match_pregpu_cpu_audit = True`.

---

## 3. Primary Confirmatory `Holm(2)` Family (`Fail-Closed 0/2 Rejections`)

### Table 2. Locked Primary Confirmatory Readout (`α_FWER = 0.05`, Evaluability Floors Enforced Without Modification)

| Confirmatory Hypothesis (`Step-Down Holm(2)`, `α_FWER = 0.05`, Locked Evaluability Floors) | `G1_tf4k`-Passing Units | Point Readout (nats) | Raw `p` (Exact Test) | **`p_Holm(2)`** | Fail-Closed Confirmatory Verdict |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`H1`: Long-4K (`T=3968, K=1004 [25.30%]`) Template-Free `2×2` DiD** (`bank4k_sha256`, `G_min = 14`) | `G = 1` (`phi4_mini`) | `-0.545525` (`0/1/0`) | `—` (`insufficient_n`) | **`—`** | **`UNTESTABLE_FAIL_CLOSED_LT14_CLUSTERS (G=1 < G_min=14; zero post-hoc gate change)`** |
| **`H2`: Pure `GQA − MHA` on Long-4K `2×2` DiD** (`in_primary_H2_pure`, `≥ 6 × 6` `G1_tf4k`-passing floor) | `0 × 0` (`0` of `18` pure models passed `G1_tf4k`) | `—` | `—` (`insufficient_n`) | **`—`** | **`UNTESTABLE_FAIL_CLOSED_LT_6X6_PURE_CLUSTERS (0x0 < 6x6; zero post-hoc gate change)`** |

*Table 2 Governance Caveat:* Under `G_min = 14` (`H1`) and `≥ 6 × 6` `G1_tf4k`-passing pure models (`H2`, where `0` of the `18` pure models passed `G1_tf4k`, yielding `0 × 0`), neither confirmatory hypothesis is evaluable, and `H1`'s single-model descriptive point value (`phi4_mini`: `-0.545525` nats; `1.5K K=388`: `-0.1064`, `1.5K K=502`: `+0.0077`) must **not** be cited as inferential confirmatory evidence in either direction. Negative `4K` DiD values also occur on `hunyuan_4b` (`-0.5162`), `mellum_4b_py` (`-0.3037`), `stablelm2_1p6b` (`-0.0158`), demonstrating genuine checkpoint-level sign heterogeneity (`17/4/0` on `all_OK`).

---

## 4. Exploratory Full-Cohort Suite (`E6`, `all_OK` `E1–E3`), Post-Hoc Diagnostics & `2×2` Dissection

### Table 3a. Pre-Specified `E6` Sensitivity & `all_OK` Extensions of `E1–E3` (With Step-Down `Holm(11)` & `BH-FDR` Reference)

| Exploratory Analysis (*NON-CONFIRMATORY*) | Registration Scope | `G` | Mean (nats) | Median (`SD`) | `pos/neg/tie` (sign `p`) | Raw `2^G` `p_2s` | `11`-Test `q_BH` / `p_Holm(11)` | Seeded `10k BCa 95% CI` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`E6a`: Un-Gated Full Cohort `Long-4K (T=3968, K=1004 [25.30%])` (`bank4k_sha256`)** | `Pre-spec E6` | `21` | `+0.235541` | `+0.2812` (`0.3935`) | 17/4/0 (`0.007197`) | `0.013492` | `0.029682` / `0.096794` | `[+0.0614, +0.3913]` |
| `E6b`: Collapse by `canonical_org` (mean-merges `Microsoft` `phi4+phi35`; `G=20`) | `Pre-spec E6` | `20` | `+0.255671` | `+0.2860` (`0.3727`) | 16/4/0 (`0.011818`) | `0.006943` | unadjusted sensitivity | `[+0.0910, +0.4150]` |
| `E6c`: Collapse by `tokenizer_sha256` (`1:1` identical multiset to `E6a` on `21 OK`) | `Pre-spec E6` | `21` | `+0.235541` | `+0.2812` (`0.3935`) | 17/4/0 (`0.007197`) | `0.013492` | unadjusted sensitivity | `[+0.0614, +0.3913]` |
| `E6d`: Borderline `G1_tf4k` (`≥12/24 & ≥3/8`; min `2`-sided `p` at `G=6` is `0.03125`) | `Pre-spec E6` | `6` | `+0.269133` | `+0.2951` (`0.5060`) | 5/1/0 (`0.218750`) | `0.218750` | unadjusted sensitivity | `[-0.1544, +0.5802]*` |
| **`E1a`: Approx. Iso-Ratio Scaling `DiD(4K, K=1004 [25.30%]) − DiD(1.5K, K=388 [25.26%])`** | `E1 on E6 all-OK` | `21` | `+0.004223` | `-0.0008` (`0.3376`) | 9/12/0 (`0.663624`) | `0.954701` | `0.954701` / `1.000000` | `[-0.1281, +0.1545]` |
| **`E1b`: Standalone Short-1.5K Iso-Ratio `DiD(1.5K, K=388 [25.26%])` (`bank4k_sha256`)** | `Add. expl. all-OK` | `21` | `+0.231318` | `+0.1244` (`0.3258`) | 17/4/0 (`0.007197`) | `0.001002` | `0.005513` / `0.010023` | `[+0.1164, +0.3947]` |
| **`E2a`: Joint Regime Contrast `DiD(4K, K=1004 [25.30%]) − DiD(1.5K, K=502 [32.68%])`** | `E2 on E6 all-OK` | `21` | `-0.119651` | `-0.0741` (`0.3255`) | 9/12/0 (`0.663624`) | `0.107909` | `0.197834` / `0.647455` | `[-0.2642, +0.0086]` |
| **`E2b`: Standalone Short-1.5K `#25–#27`-Budget `DiD(1.5K, K=502 [32.68%])` (`bank4k_sha256`)** | `Add. expl. all-OK` | `21` | `+0.355192` | `+0.3411` (`0.3957`) | 19/2/0 (`2.21e-04`) | `2.13e-04` | `0.002339` / `0.002339` | `[+0.2074, +0.5441]` |
| **`E3 (PROSE)`: Real `WikiText-2` Test Paragraphs (`4K, K=1004`, `bank4k_sha256`)** | `E3 on E6 all-OK` | `21` | `+0.183152` | `+0.1718` (`0.6537`) | 13/8/0 (`0.383310`) | `0.215083` | `0.337988` / `1.000000` | `[-0.1516, +0.4110]` |
| **`E3 (CODE)`: 8-Language Source Snippets (`4K, K=1004`, `bank4k_sha256`)** | `E3 on E6 all-OK` | `21` | `+0.309413` | `+0.2899` (`0.4678`) | 18/3/0 (`0.001490`) | `0.006721` | `0.024642` / `0.060485` | `[+0.1034, +0.4998]` |
| **`E3 (JSONLOG)`: Nested JSON & Distributed Logs (`4K, K=1004`, `bank4k_sha256`)** | `E3 on E6 all-OK` | `21` | `+0.214057` | `+0.1110` (`0.4270`) | 15/6/0 (`0.078354`) | `0.012099` | `0.029682` / `0.096794` | `[+0.0791, +0.4649]` |

*Table 3a Statistical Notes:* (1) `p_Holm(11)` reports exact step-down Holm-Bonferroni adjusted `p`-values ($\tilde{p}_{(k)} = \max_{j \le k} \min(1, (11 - j + 1) p_{(j)})$ across the post-hoc `11`-test exploratory reference family: `E6a`, `E1a/b`, `E2a/b`, `E3×3`, `E5×3`; e.g., `E6a` is rank `k = 5` after `E2b, E1b, E3_CODE, E3_JSONLOG`, inheriting `max(8 × 0.0120993, 7 × 0.0134916) = 0.096794`). Only the standalone against-zero `1.5K` tests `E2b` (`p_Holm(11) = 0.002339`) and `E1b` (`p_Holm(11) = 0.010023`) — which test `1.5K` DiD `≠ 0` rather than length-scaling `ΔDiD` — survive `Holm(11) ≤ 0.05`, whereas `E6a` (`q_BH = 0.029682`, `p_Holm(11) = 0.096794`), `E3 CODE` (`q_BH = 0.024642`), and `E3 JSONLOG` (`q_BH = 0.029682`, where binomial sign `p_sign = 0.078354` exceeds `0.05`) pass `BH-FDR ≤ 0.05` only (`E6b–E6d` are unadjusted clustering/borderline aliases; `*` marks `BCa` interval on `G = 6` as low-`G` descriptive only). (2) `E1b` (`1.5K K=388`, mean `+0.2313`, `min = -0.1105`) has smaller raw `p_2s` (`0.001002`) than `E6a` (`4K K=1004`, mean `+0.2355`, `min = -0.5455`, `p_2s = 0.013492`) because cross-model `SD` is `0.3258` (`d_z = 0.710`) at `1.5K` vs `0.3935` (`d_z = 0.599`) at `4K`. Post-hoc shifted exact sign-flip TOST on `E1a` (`+0.0042` nats, `90% CI [-0.1114, +0.1245]`) rejects `|Δ| ≥ 0.15` (`p_TOST = 0.031357`) and `|Δ| ≥ 0.25` (`p_TOST = 0.002086`), but fails `±0.10` nats (`p_TOST = 0.103193`).

### Table 3b. Unregistered Post-Hoc Diagnostic Gate-Curve & Subgroup Slices (*Descriptive Only*)

| Post-Hoc Diagnostic Slice (*UNREGISTERED; Descriptive Attrition & Subgroup Sensitivity Only; Gate-Selected Slices Carry Outcome-Selection Bias*) | `G` | Mean (nats) | Median (`SD`) | `pos/neg/tie` (sign `p`) | Unadjusted `2^G` `p_2s` | Seeded `10k BCa 95% CI` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `gate_total_hits_ge_11of24_bank4k` | `12` | `+0.305514` | `+0.3393` (`0.3888`) | 11/1/0 (`0.006348`) | `0.020996` | `[+0.0780, +0.4914]` |
| `gate_total_hits_ge_10of24_bank4k` | `13` | `+0.280797` | `+0.2999` (`0.3828`) | 11/2/0 (`0.022461`) | `0.021973` | `[+0.0647, +0.4645]` |
| `gate_total_hits_ge_8of24_bank4k` | `15` | `+0.333261` | `+0.3787` (`0.3813`) | 13/2/0 (`0.007385`) | `0.005493` | `[+0.1252, +0.5023]` |
| `GQA_only_all_OK_4k_K1004` | `12` | `+0.280137` | `+0.3393` (`0.4474`) | 10/2/0 (`0.038574`) | `0.055176` | `[+0.0036, +0.4918]` |
| `MHA_only_all_OK_4k_K1004` | `9` | `+0.176079` | `+0.0411` (`0.3239`) | 7/2/0 (`0.179688`) | `0.160156` | `[+0.0011, +0.3997]` |
| `pure_H2_18_subset_pooled_all_OK_4k_K1004` | `18` | `+0.252593` | `+0.2860` (`0.3624`) | 15/3/0 (`0.007538`) | `0.009209` | `[+0.0837, +0.4077]` |

### Table 4a. Static `s = 0` Multi-Regime Arm Panel (Exploratory Full Cohort, `n = 21` `OK` Checkpoints)

| Static `s = 0` Arm (`n = 21` `OK` Models, Exploratory Un-Gated Panel; `KL` in `FP64` nats) | `4K (K=1004)` Mean `KL` | `4K` Med `KL` | `4K` Acc | `4K` Ret (`kvh`) | `1.5K (K=502)` Mean `KL` | `1.5K (K=502)` Acc | `1.5K (K=388)` Mean `KL` (`Acc`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Full FP16 Cache Reference (`K = T`, derived 3-genre mean Acc)* | `0.0000` | `0.0000` | `41.93%` | `100.00%` | `0.0000` | `44.05%` | `0.0000` (`44.05%`) |
| **`pyramid_kv_shared`** | `3.8177` | `3.9652` | `1.85%` | `27.65%` | `3.6833` | `3.97%` | `4.0826` (`2.25%`) |
| **`inv_pyramid_kv_shared`** | `3.5670` | `3.8298` | `3.57%` | `31.90%` | `3.2484` | `4.37%` | `3.7158` (`2.12%`) |
| **`pyramid_kv_shared_propR`** | `3.4860` | `3.7858` | `3.97%` | `31.23%` | `3.1918` | `6.61%` | `3.8101` (`2.65%`) |
| **`inv_pyramid_kv_shared_propR`** | `3.4708` | `3.5503` | `4.10%` | `31.87%` | `3.1121` | `4.50%` | `3.6746` (`2.51%`) |
| **`pyramid_kv_shared_fixA`** | `4.0410` | `4.1971` | `1.19%` | `19.95%` | `3.8416` | `2.12%` | — |
| **`shared_layer`** | `3.3663` | `3.2939` | `4.89%` | `32.00%` | `2.9730` | `7.80%` | — |
| **`per_kv_head`** | `3.3898` | `3.5214` | `2.25%` | `25.75%` | `2.9256` | `5.95%` | — |
| **`consensus_lam075_w32_avg5`** | `3.4069` | `3.4368` | `4.10%` | `29.76%` | `3.0948` | `6.22%` | — |
| **`streaming`** | `4.5676` | `4.7998` | `0.00%` | `0.00%` | `4.7080` | `0.00%` | — |

*Table 4a Notes:* `Full FP16 Cache Reference` `Acc` (`41.93%` at `4K`; `44.05%` at `1.5K`, shared prefill across `K = 502` and `K = 388`) is a derived composite equal to the unweighted 3-genre mean of `eval_{4k,1p5k}_full_fp16_acc_mean_by_genre`. `4K Ret (kvh)` (`retain_frac_kvh`) is the mean fraction of `(layer, KV-head)` caches retaining `value_token_index` under `w = 32` prefill window scoring before `q_ids` is observed (`0.00%` for `streaming`, `19.95%` for `pyramid_kv_shared_fixA`, and `25.75%–32.00%` across the remaining `7` non-`streaming`, non-`fixA` arms, starting at `per_kv_head = 25.75%`). Across all `8` non-`streaming` compressed arms, `4K Mean KL` spans `3.3663–4.0410` nats (`3.3663–3.8177` excluding `fixA`) and `4K Acc` spans `1.19%–4.89%` (`1.5K K = 502`: `2.12%–7.80%`).

### Table 4b. Long-4K (`K = 1004`) Exact `2×2` Simple Effects & Secondary Contrasts (`all_OK bank4k_sha256` `G = 21`)

| `2×2` Simple Effect / Secondary Contrast (`4K, K=1004`, `all_OK bank4k_sha256` `G = 21`) | Mean (nats) | Median | `pos/neg/tie` (sign `p`) | Unadjusted Exact `2^G` `p_2s` |
| :--- | :---: | :---: | :---: | :---: |
| **`inv_fixedR - pyr_fixedR (4K, K=1004)`** | `-0.2508` | `-0.2615` | 7/14/0 (`0.189247`) | `0.074350` |
| **`inv_propR - pyr_propR (4K, K=1004)`** | `-0.0152` | `-0.0029` | 10/11/0 (`1.000000`) | `0.791860` |
| **`pyr_propR - pyr_fixedR (4K, K=1004)`** | `-0.3317` | `-0.3915` | 2/19/0 (`2.21e-04`) | `1.59e-04` |
| **`inv_propR - inv_fixedR (4K, K=1004)`** | `-0.0961` | `-0.0664` | 5/16/0 (`0.026604`) | `0.009869` |
| **`fixA - pyr_fixedR (4K, K=1004)`** | `+0.2233` | `+0.1115` | 16/5/0 (`0.026604`) | `0.005381` |
| **`fixA - pyr_propR (4K, K=1004)`** | `+0.5550` | `+0.4916` | 21/0/0 (`9.54e-07`) | `9.54e-07` |
| **`cons075 - shared (4K, K=1004)`** | `+0.0406` | `+0.0029` | 11/10/0 (`1.000000`) | `0.213896` |
| **`perhead - shared (4K, K=1004)`** | `+0.0235` | `-0.0032` | 10/11/0 (`1.000000`) | `0.798183` |

*Descriptive Decomposition Note on Table 4b:* Exact arithmetic closure holds to machine precision: `DiD(1004) = [inv_propR − pyr_propR] − [inv_fixedR − pyr_fixedR] = (-0.015213) − (-0.250754) = +0.235541` nats. Under proportional `R_l` (`propR`), `inv_propR − pyr_propR` is `-0.0152` nats (`10/11/0`, `p_2s = 0.791860`); under fixed `R = 500` (`fixedR`, `prespec.regime_L_long_4k_primary.recent_keep_fixedR`), `inv_fixedR − pyr_fixedR` is `-0.2508` nats (`7/14/0`, `p_2s = 0.074350`, non-significant alone), while switching `pyramid_kv_shared` from `fixedR` to `propR` lowers `KL` across `19/21` clusters (`pyr_propR − pyr_fixedR = -0.3317` nats, `2/19/0`, `p_2s = 1.59e-04`), consistent with deep-layer middle-budget compression under `fixedR` (hypothesis). Meanwhile, `fixA − pyr_propR = +0.5550` nats (`21/0/0`, `p_2s = 9.54e-07`) varies both `A_l` and `R_l` schedules simultaneously and is a descriptive two-schedule comparison rather than a single-factor contrast.

---

## 5. Exploratory Observational Architecture Comparison (`E4`, `E5`: `GQA` vs `MHA`) & `LOLO` Stability

### Table 5a. Scale-Restricted Within-Organization `(GQA − MHA)` Pairs (`E4`, Descriptive `1/2` Orgs Evaluable)

| Organization (`E4` Within-Org Pair, `1/2` Evaluable, Descriptive Only) | `GQA` Model (`GiB`, `G1 /24`) | `MHA` Model (`GiB`, `G1 /24`) | `GQA 4K DiD` | `MHA 4K DiD` | `Δ(GQA − MHA) 4K` | `Δ 1.5K (388 / 502)` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Microsoft`** | `phi4_mini` (`7.14`, `16/24`) | `phi35_mini` (`7.12`, `14/24`) | `-0.5455` | `+0.2114` | `-0.7569` | `-0.3186` / `-0.3334` |
| **`Alibaba`** *(attrition)* | `qwen3_4b` (`7.49`, `11/24`) | `qwen15_4b` (`ERROR`: Colab T4 runtime attrition) | `+0.7338` | — | — | — |

### Table 5b. Exploratory Between-Group `GQA − MHA` Exact Permutation Contrasts (`E5`, *Equivalence Not Established*)

| Exploratory `GQA − MHA` Contrast (*Observational — Equivalence Not Established*) | Registration Scope | `#GQA × #MHA` | `GQA` Mean | `MHA` Mean | `Δ(GQA − MHA)` | `Hedges g` (`df`) | Exact Perm `p_2s` (`num/den`) | Seeded Boot `95% CI` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Pure `1:1` `H2` Clusters (`4K, K=1004`, `all_OK`)** | `Add. expl. all-OK` | `10 × 8` | `+0.3173` | `+0.1717` | `+0.1457` | `0.380` (`16`) | `0.413296` (`18,085/43,758`) | `[-0.1837, +0.4474]` |
| Pure `1:1` `H2` Clusters (`Short-1.5K Iso-Ratio K=388`, `all_OK`) | `Add. expl. all-OK` | `10 × 8` | `+0.2858` | `+0.1743` | `+0.1115` | `0.310` (`16`) | `0.504388` (`22,071/43,758`) | `[-0.1987, +0.3944]` |
| Pure `1:1` `H2` Clusters (`Short-1.5K K=502`, `all_OK`) | `Add. expl. all-OK` | `10 × 8` | `+0.4110` | `+0.2967` | `+0.1143` | `0.257` (`16`) | `0.586658` (`25,671/43,758`) | `[-0.2995, +0.4701]` |
| Include `Microsoft`, Exclude Shared-Bank `Alibaba` (`4K, K=1004`, `all_OK`) | `Post-hoc sensitivity` | `11 × 9` | `+0.2389` | `+0.1761` | `+0.0628` | `0.152` (`18`) | `0.727066` (`122,118/167,960`) | `[-0.2694, +0.3732]` |
| Pure `1:1` `H2` Clusters (`4K, K=1004`, `gate ≥ 8/24`, *INCONCLUSIVE*) | `Post-hoc gate slice` | `7 × 5` | `+0.4577` | `+0.2791` | `+0.1786` | `0.531` (`10`) | `0.339646` (`269/792`) | `[-0.1568, +0.5098]` |

- **Scale-restricted composition, pre-specified size-stratified permutation & post-hoc continuous-GiB OLS (`E5`):** In `pure_H2` (`10 GQA × 8 MHA`), `≥ 5.0 GiB` FP16 composition is `7/10` `GQA` (`mean = 5.77 GiB`) vs `3/8` `MHA` (`mean = 4.49 GiB`). Alongside the unstratified `10 × 8` exact permutation (`+0.1457` nats, `p_2s = 0.413296`, `Hedges g = 0.380` using standard small-sample approximation $J(\mathrm{df}) \approx 1 - 3/(4\,\mathrm{df}-1)$ at `df = 16`), the pre-specified `< 5.0 GiB` vs `≥ 5.0 GiB` size-stratified exact permutation gives `weighted Δ = +0.2210` nats (`p_2s = 0.246726` [`1,658/6,720`]), and a post-hoc continuous FP16-size-adjusted OLS sensitivity (`DiD_4K ~ I(GQA) + GiB_centered`, `n = 18`) gives partial `β_GQA = +0.2312 ± 0.1777` nats (`50k`-perm `p_2s = 0.200856`).
- **Pre-specified continuous `log2(H_q / H_kv)` slope & interval uncertainty:** Across all `21` `OK` models, OLS slope = `+0.0307` nats per doubling of `H_q/H_kv` (`Spearman ρ = +0.1976`, `50k`-perm `p_2s = 0.386992`); across `18` pure `1:1` models, slope = `+0.0308` (`Spearman ρ = +0.1775`, `p_2s = 0.478130`). Because pre-GPU Monte Carlo power at `10 × 8` is only `0.47` (`Holm(2)`) / `0.49` (raw `α = 0.05`) even at `d = 1.0`, and the `10 × 8` `95% Boot CI [-0.1837, +0.4474]` (`90% Boot CI [-0.1294, +0.4009]`, width `0.5303` nats) spans both `0` and large positive differences, all `E5` architectural contrasts are **`INCONCLUSIVE — EQUIVALENCE NOT ESTABLISHED`**.

### Table 5c. Leave-One-Cluster-Out (`LOLO`) Jackknife Influence Check on `E6a` (`21/21` Dependent Folds Unadjusted `p ≤ 0.05`, Max `p = 0.026518`)

| Dropped `bank4k_sha256` Cluster (`LOLO` on `E6a` `4K`, `G − 1 = 20`, Exact `2^20` Sign-Flip, *Dependent Jackknife Folds*) | Mean (nats) | Median | `pos/neg/tie` | Unadjusted Exact `2^20` `p_2s` |
| :--- | :---: | :---: | :---: | :---: |
| `danube3_4b` | `+0.228382` | `+0.2463` | 16/4/0 | `0.021145` |
| `ds_coder_1p3b` | `+0.233258` | `+0.2512` | 16/4/0 | `0.019346` |
| `exaone40_1p2b` | `+0.232773` | `+0.2463` | 16/4/0 | `0.019527` |
| `falcon3_3b` | `+0.221503` | `+0.2463` | 16/4/0 | `0.023294` |
| `glm_edge_4b` | `+0.226732` | `+0.2463` | 16/4/0 | `0.021523` |
| `granite33_2b` | `+0.216836` | `+0.2463` | 16/4/0 | `0.024508` |
| `hunyuan_4b` | `+0.273130` | `+0.2860` | 17/3/0 | `0.003691` |
| `llama32_3b` | `+0.232324` | `+0.2463` | 16/4/0 | `0.019707` |
| `llmjp3_3p7b` | `+0.245459` | `+0.2860` | 16/4/0 | `0.014288` |
| `mellum_4b_py` | `+0.262504` | `+0.2860` | 17/3/0 | `0.007206` |
| `minichat_3b` | `+0.247303` | `+0.2860` | 16/4/0 | `0.013496` |
| `olmo2_1b` | `+0.217611` | `+0.2463` | 16/4/0 | `0.024340` |
| `phi35_mini` | `+0.236747` | `+0.2860` | 16/4/0 | `0.017960` |
| `phi4_mini` | `+0.274594` | `+0.2860` | 17/3/0 | `0.003260` |
| `pleias_3b` | `+0.237567` | `+0.2860` | 16/4/0 | `0.017647` |
| `qwen3_4b` | `+0.210628` | `+0.2463` | 16/4/0 | `0.025484` |
| `salamandra_2b` | `+0.245263` | `+0.2860` | 16/4/0 | `0.014360` |
| `sarashina22_3b` | `+0.200569` | `+0.2463` | 16/4/0 | `0.026518` |
| `smollm2_1p7b` | `+0.210372` | `+0.2463` | 16/4/0 | `0.025541` |
| `stablelm2_1p6b` | `+0.248108` | `+0.2860` | 17/3/0 | `0.013157` |
| `to_fox1_1p6b` | `+0.244692` | `+0.2860` | 16/4/0 | `0.014647` |

*Table 5c Note:* `LOLO` folds share `19/20` clusters pairwise and are strongly dependent jackknife influence checks confirming no single cluster drives `E6a` (jackknife means span `+0.2006` to `+0.2746` nats), **not** `21` independent replications.

---

## 6. Limitations, Future Pilot Gate Design & 1-Click Verification

1. **Confirmatory Non-Evaluability Due to Unpiloted Zero-Shot `G1_tf4k` Gate:** Transferring a `15/24 & 4/8` exact single-token `argmax` gate calibrated on `4`-shot formatted ledgers directly to zero-shot unformatted prose/code/JSON without an unregistered pilot calibration set caused `20/21` checkpoints to fail `G1_tf4k`, rendering primary `H1` and `H2` fail-closed `UNTESTABLE` (`0/2` rejections). Future template-free pre-registrations will run a separate unregistered pilot cohort logging top-`k` non-target argmax tokens and pre-register a **target-sequence log-likelihood ratio over distractors** gate.
2. **Observational Confounding & Static `s = 0` Scope:** Checkpoints mix base and instruct/chat models (`d_z` denotes paired cluster standardized mean difference `mean/SD`; `Hedges g` denotes two-sample bias-corrected standardized difference across `GQA` vs `MHA`), diverse tokenizers (`KL` measured against each model's own full-cache `P_full`), head dimensions `D ∈ {64..256}`, and depths `L ∈ {16..40}`; `10 × 8` sample sizes have low power for `|g| < 1.0` (`EQUIVALENCE NOT ESTABLISHED`). Results cover static `s = 0` `FP64 KL_full` at `T = 3968` and `T = 1536` on `Tesla T4` GPUs.
3. **Zero Code Drift & Hosted 1-Click Pure-NumPy Verifier:** Self-deposited CERN Zenodo preprint (`CC-BY-4.0`, non-peer-reviewed); **`0` edits to `omri/` package code** (`OMRI v1.3.2`, `10.5281/zenodo.25680366`, bundle SHA `6ae4ae04320cac82e6728fcf950c069e65eb3b5ea5739fb77c3e6e67b3d5a724`). `verify_paper28_numbers.py` (`SHA-256: 1a96ec23b934fe22744a547c3554c156183471ea2a88f749bb6ea081d2057580`, deposited in CERN Zenodo and `benchmarks/scripts/verify_paper28_numbers.py`) independently recomputes all SHA-256 chains, timestamps, fail-closed `Holm(2)` verdicts, permutation-invariant `BCa` intervals, exact `2^21` sign-flip enumerations, and exact $\binom{18}{10}$ two-sample permutations in `~1–2 s` on modern multi-core CPUs (`Python 3.13` / NumPy on `ARM64` or `x86_64`, `0` GPU, `0` internet).

---

*Released as Standalone Preprint `#28` on CERN Zenodo (`CC-BY-4.0` paper/data; frozen `OMRI v1.3.2` `Apache-2.0` software).*

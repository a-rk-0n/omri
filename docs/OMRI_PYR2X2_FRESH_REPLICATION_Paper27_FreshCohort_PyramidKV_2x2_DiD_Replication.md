# OMRI Preprint #27 (`OMRI-PYR2X2-FRESH-REPLICATION`): Externally Pre-Registered `model_id`-Fresh Replication of the `2×2` PyramidKV `(Direction × Split)` DiD Using Frozen `OMRI v1.3.2`

**Author:** Mike Mantush (ORCID: [`0009-0004-8539-6661`](https://orcid.org/0009-0004-8539-6661)), Arkon Research  
**Frozen Software Under Test:** `OMRI v1.3.2` ([`10.5281/zenodo.25680366`](https://doi.org/10.5281/zenodo.25680366), `omri_bundle_sha256: 6ae4ae04320cac82e6728fcf950c069e65eb3b5ea5739fb77c3e6e67b3d5a724`, **`0` modifications to `omri/` package code**; `Apache-2.0` software, `CC-BY-4.0` paper/data)  
**External Pre-Registration DOI (`v2`, Published *Strictly Before* Any GPU Forward Pass):** [`10.5281/zenodo.25701037`](https://doi.org/10.5281/zenodo.25701037) (Concept [`10.5281/zenodo.25700950`](https://doi.org/10.5281/zenodo.25700950), UTC **`2026-12-28T00:06:13Z`**, `prespec_v2 SHA-256: 1817a6aefc03c59489395a88338d8bdd3500e1c2c4d625075aac0d5ae71c3c55`; amendment note: `v1` `10.5281/zenodo.25700951` hit a `_LazyAutoMapping.get` default-arg typo in the *pre-GPU driver script* `scripts/omri_p27_01b_pregpu_tok_audit_and_lock_prespec.py` — **not** inside `omri/` — and was amended to `v2` before launching any GPU shard; `prereg_timestamp_violations = 0`)  
**Parent Studies Replicated:** Preprint `#25` H1 ([`10.5281/zenodo.25673298`](https://doi.org/10.5281/zenodo.25673298), `+0.760143` nats, `p_Holm = 0.012039`) & Preprint `#26` H2 ([`10.5281/zenodo.25680401`](https://doi.org/10.5281/zenodo.25680401), `+0.704137` nats, `p_Holm = 0.006348`)  
**Motto:** *`Science ≈ Result(Criticism) | Honesty, Reproducibility, Openness`*

> **Publication Status Disclosure:** Self-deposited CERN Zenodo scientific preprint; **not** peer-reviewed by an academic journal or conference. Multi-model LLM consilium reviews document internal arithmetic/methodological audits only. **`26` pinned `model_id`-fresh checkpoints** (`0/22` overlap with the `22`-checkpoint `#25/#26` manifest) were attempted on homogeneous free-tier Google Colab **`1× Tesla T4 (sm_75, NO FlashAttention-2)`** containers (`torch 2.14.1+cu130`, `CUDA 13.0`, pinned `transformers 5.20.2`, **`1` shared `pip_freeze_sha256` `abff8b66a762d240...`**, **`0` layers / `0 B` CPU offload**, **`trust_remote_code = False`**, `EN × RU` only, fresh synthetic PRNG seed **`20270527`**, `0/96` exact prompt collisions vs `#22–#26`).

---

## Abstract

Preprints `#25` (`10.5281/zenodo.25673298`) and `#26` (`10.5281/zenodo.25680401`) rejected the null hypothesis of zero `2×2` PyramidKV `(Direction × Split)` interaction DiD on their pooled `G = 17` cohort (`+0.760143` and `+0.704137` nats), while `#26`'s subsets (`continuity_11`: `p_Holm = 0.0625`; `new_p24_6`: `p_Holm = 0.1875`) were individually non-significant. Here we execute an externally pre-registered, zero-code-drift replication using **frozen unmodified `OMRI v1.3.2`** (`10.5281/zenodo.25680366`) on **`26` attempted `model_id`-fresh checkpoints** (`0` overlap with the `22` `#25/#26` `model_id`s; **`25` `OK`**, **`1` unplanned runtime attrition `microsoft/phi-2`**, **`20` tokenizer lineage tags among `OK`** / `21` attempted).

We evaluate static `s = 0`, `FP64` full-vocab `KL_full` (no `eps`), `K = 502 = S(4) + R(249) + A(249)`, raw ICL concatenation (no chat template or thinking mode), and `96` `EN × RU` eval prompts (`24/cell`, disjoint from `128` `G1_w1` gate prompts at `32/cell`, `seed = 20270527`). **`16` `OK` models pass `G1_w1` (`≥ 24/32` across all `4` cells)**.

- **Lineage-Independence Caveat (Upfront):** *"Fresh"* means **`model_id`-fresh only**. Of the `16` passing models, `3/16` share an exact `#26` `tokenizer.json` SHA-256 (`olmo_1b_0724`, `sarashina22_1b`, `yi_6b_chat`; excluding them leaves `G = 13`, mean **`+0.5736` nats**, `p = 0.016846`). The `strict_no_p25_p26_tok_or_base_overlap` stratum (`G = 7`, excluding exact `#26` tokenizers and pre-flagged same-generation overlaps while still retaining `4` sister-generation relatives) is **positive but NOT independently significant at `α = 0.05`**: mean **`+0.3450` nats** (`5/2/0`, `p = 0.171875`, BCa `[-0.1052, +0.7467]`). Excluding those `4` sister-generation relatives as well leaves only **`G = 3`** (`glm_edge_4b`, `hunyuan_4b`, `rakuten2_mini`; mean `+0.5819` nats, `p = 0.500000`, uninformative since minimum attainable two-sided sign-flip `p = 0.25`).
- **Confirmatory `m = 1` Result (`α = 0.05`, NO Holm tax — *REPLICATED under pre-registered test (NOT demonstrated lineage-independent; both literal prespec_v2 tokenizer_sha256 G=16 [p=0.002716] and rendered-bank G=14 [p=0.004883] reject H0)*):**
  - *Literal `prespec_v2` `tokenizer_sha256` rule (`G = 16`, all `16` unique):* mean **`+0.700897` nats** (median `+0.584004`, `SD = 0.8082`, `13/3/0`, continuous `exact_2pow16` **`p = 0.002716`**, exact binomial sign test **`p = 0.021271`**, descriptive `10k BCa 95% CI [+0.3566, +1.1068]`).
  - *More aggressively clustered `#26`-parity rendered-bank collapse (`bank_sorted_hashes_sha256`, `G = 14`, JSON primary flag; **prespec operationalization deviation disclosed in §1**):* mean **`+0.693754` nats** (median `+0.869021`, `SD = 0.7463`, `Cohen d_z = 0.930`, `11/3/0`, continuous `exact_2pow14` `80/16,384 = 0.0048828125`, rounds to **`0.004883`**, descriptive `Wilcoxon p = 0.006714`, `Hodges-Lehmann = +0.6712`, descriptive `10k BCa 95% CI [+0.3186, +1.0697]`). Its magnitude-free **exact binomial sign test** gives **`p = 0.057373`** (reflecting ~`75%` pre-specified power at `G = 14, d = 0.77` and dependence on effect magnitudes under joint sign-reversal invariance).
- **Small-telescopes & verification:** `#26` `d_33%` normal approx = `0.3368` nats (exact noncentral-`t` `df = 16` ≈ `0.3723` nats) — exceeded by point estimates only (descriptive `G = 14` BCa lower bound `+0.3186` lies below both). Normal-approximate, non-independent diagnostic `BF_10` (vs `#26 H2` alone) is detailed in §4. `verify_paper27_numbers.py` independently verifies all headline stats, sign test, `16` unique `tokenizer_sha256`s, and `BF_10` in pure NumPy.

---

## 1. Pre-Registration, Collapse Rule, Power Calibration & Exact Equations

- **Amendment transparency (`v1 → v2`, strictly pre-GPU):** `v1` pre-registration (`10.5281/zenodo.25700951`, `0` GPU shards launched) encountered a `_LazyAutoMapping.get` missing-default typo inside the pre-GPU local compatibility driver (`scripts/omri_p27_01b_pregpu_tok_audit_and_lock_prespec.py`, **not** `omri/` package code). `v2` (`10.5281/zenodo.25701037`, UTC `2026-12-28T00:06:13Z`) fixed `.get(type(cfg), None)` and reused `#26`'s decoupled `head_dim` validator *before* launching any GPU shard (`min_shard_launch_utc = 2026-12-28T01:38:19Z` — `92 min 6 s` after `v2` publication; `max_shard_launch_utc = 2026-12-28T02:09:46Z`, **`0` timestamp violations**). Hypotheses, gates, equations, and `seed = 20270527` were unchanged.
- **Deviation from Pre-Registration — Collapse Rule Operationalization:** `prespec_v2` literally specified `"sharing identical tokenizer_sha256 within #27"`, under which all `16` `G1`-passing models are unique (**`G = 16`, mean `+0.700897`, `13/3/0`, `exact_2pow16 p = 0.002716`, exact binomial sign test `p = 0.021271`**). Our aggregation script also applies `#26`'s rendered-bank collapse rule (`prompt_disjointness_audit.bank_sorted_hashes_sha256`, which carries the JSON `reject_alpha05_same_dir` flag): it is **more aggressively clustered** (not mathematically guaranteed monotone in `p`), merging `codellama_7b` (`dcb4337b`) + `amberchat_7b` (`8eea70c4`) into `codellama_7b+1(3c6e31be85e0)` and `kakaonano_2p1b` (`fcbb5aea`) + `nvidia_minitron_4b` (`79e3e522`) into `kakaonano_2p1b+1(7edaf00a6523)` because each pair rendered byte-identical `96`-prompt token-ID sequences despite differing `tokenizer.json` file hashes (**`G = 14`, mean `+0.693754`, `11/3/0`, `exact_2pow14` `80/16,384 = 0.0048828125`, rounds to `0.004883`, exact binomial sign test `p = 0.057373`**). Collapsing by `tok_lineage_tag` yields **`G = 15`, mean `+0.659604`, `p = 0.003784`**. All three rules clear `α = 0.05` (`m = 1`; do not treat as multiple confirmatory tests). Note `unique_gpu_uuids_among_ok = 25` (confirming same-second UTC launches such as `yi_6b_chat` / `vikhr_q25_1p5b` at `02:09:46Z` ran on distinct containers). Monte Carlo rows use seed `20270527 + G`.
- **Exact Equation (Verbatim `v1.3.2`):** `For L > 1, k_mean=502, S=4, R_base=249, A_mean=k_mean-S-R_base=249: K_l = 502 + trunc_0(249 * (L - 1 - 2*l) / (L - 1)) [signed integer truncation toward zero]; K^inv_l = K_{L-1-l}. fixed_R: R_l = 249, A_l = K_l - 253. propR: R_l = ceil((K_l - 4) / 2) = ((K_l - 4) + 1) // 2 >= 125, A_l = floor((K_l - 4) / 2) = (K_l - 4) // 2 >= 124 (0 blackout layers). fixA (exploratory): A_l = floor((min(K) - 4) / 2) = 124, R_l = K_l - 128 >= 125. Tie-break for middle top-A_l: (-avg_pool1d_zero_pad_5(sum_m s_{m, S:T-R_l})[u], +u).`
- **Dual `13`-Gram Shingle Audit vs `#22–#26` (Boilerplate-Overlap Caveat):** All `25` `OK` checkpoints have **`0/96` exact full-prompt SHA-256 collisions** vs all `5` prior seeds (`#22–#26`) and **`0/96` within-bank duplicates**. However, because `build_evict_policy_2x2_items` reuses a shared structural ledger template while regenerating randomized entity/value assignments, raw `13`-gram Jaccard stays high: full word ∈ `[0.9598, 0.9731]` (mean `0.9644`); full token ∈ `[0.9830, 0.9833]` (mean `0.9831`); body word ∈ `[0.9553, 0.9710]` (mean `0.9606`); body token ∈ `[0.9817, 0.9820]` (mean `0.9818`). Thus `0/96` exact non-collision verifies *distinct instantiated prompts*, **not** structurally novel templates.
- **Pre-GPU Monte Carlo Continuous `2^G` Sign-Flip Power (`4,000 × 400` draws, `α = 0.05` two-sided, from `prespec_v2`):**

| `G_clusters` | `d = 0.55` | `d = 0.60` | `d = 0.70` | `d = 0.77` (`#26`) |
| :---: | :---: | :---: | :---: | :---: |
| `14` | `0.4452` | `0.5320` | `0.6645` | `0.7485` |
| `16` | `0.5363` | `0.6088` | `0.7248` | `0.8063` |
| `18` | `0.5930` | `0.6735` | `0.7963` | `0.8678` |
| `20` | `0.6385` | `0.7133` | `0.8438` | `0.9058` |
| `22` | `0.6950` | `0.7588` | `0.8765` | `0.9267` |

- **Provenance Digests (`SHA-256`):** `prespec_v2 = 1817a6aefc03c59489395a88338d8bdd3500e1c2c4d625075aac0d5ae71c3c55` · `design_consilium = a443aab771502ff81b2e34ce550fe2b0f50bc57ac2dfc357ba7de411e28e8b70` · `empirical = 6bc34d848d392089822e0983f616e45e5a081fea64255587704c30a525ce85c0` · `sensitivity = 6db4de4e03d1e87367a78cc68da05e528c11cd48f125a3cd7e0a7ce9532540a6` · `omri_bundle = 6ae4ae04320cac82e6728fcf950c069e65eb3b5ea5739fb77c3e6e67b3d5a724` · `pip_freeze_lines = abff8b66a762d240f3b316894f1ac09794f705e091ee9b76e4c42cd9ff4f1df4` · `pip_freeze_file = b2397c0c59c790a88ea67788478d35684beeaa018873cd3eda602c1a93108a58`

---

## 2. Attempted `26`-Model `model_id`-Fresh Cohort (`0/22` Historical `model_id` Overlap)

### Table 1. Pre-Reg Ordering, Tokenizer Independence, `G1_w1` Gate & Static `2×2` DiD

| `family_id` (`model_id`) | Org / `tok_tag` (`tok:SHA[:8]`) | `p26` Tok / `NoSameGen` | (`H_q`,`H_kv`,`D`,`L`) | `shard_launch_utc` | Backend / Status | `G1_w1 EN×RU /32` | `2×2` DiD (nats) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `amberchat_7b` (`LLM360/AmberChat`) | `LLM360_MBZUAI` / `llama2_sp_32k` (`8eea70c4`) | `N` / `N` | (32,32,128,32) | `2026-12-28T01:50:40Z` | `eager` (`OK`) | 31/31/32/32 (`✓`) | **`+0.1002`** |
| `calm2_7b` (`cyberagent/calm2-7b-chat`) | `CyberAgent` / `calm2_65k` (`65f99da0`) | `N` / `✓` | (32,32,128,32) | `2026-12-28T01:40:41Z` | `eager` (`OK`) | 32/20/32/29 (`~`) | **`+0.3524`** |
| `codellama_7b` (`codellama/CodeLlama-7b-Instruct-hf`) | `Meta_CodeLlama` / `codellama_sp_32k` (`dcb4337b`) | `N` / `✓` | (32,32,128,32) | `2026-12-28T01:46:31Z` | `eager` (`OK`) | 32/32/32/32 (`✓`) | **`+0.2628`** |
| `danube2_1p8b` (`h2oai/h2o-danube2-1.8b-chat`) | `H2O_Danube2` / `mistral_sp_32k` (`e2d03d57`) | `N` / `N` | (32,8,80,24) | `2026-12-28T02:05:23Z` | `eager` (`OK`) | 32/32/30/14 (`✗`) | **`-0.2821`** |
| `exaone40_1p2b` (`LGAI-EXAONE/EXAONE-4.0-1.2B`) | `LGAI_EXAONE4` / `exaone4_102k` (`523b1103`) | `N` / `✓` | (32,8,64,30) | `2026-12-28T01:40:35Z` | `eager` (`OK`) | 31/32/32/18 (`✗`) | **`+1.8572`** |
| `falcon3_3b` (`tiiuae/Falcon3-3B-Instruct`) | `TII_UAE` / `falcon3_131k` (`96c1b627`) | `N` / `✓` | (12,4,256,22) | `2026-12-28T01:38:19Z` | `eager` (`OK`) | 0/0/10/15 (`✗`) | **`+0.1762`** |
| `glm_edge_4b` (`THUDM/glm-edge-4b-chat`) | `Zhipu_GLM` / `glm_59k` (`f78a0fcf`) | `N` / `✓` | (24,6,128,40) | `2026-12-28T02:03:18Z` | `eager` (`OK`) | 32/29/32/31 (`✓`) | **`+0.7259`** |
| `granite31_2b` (`ibm-granite/granite-3.1-2b-instruct`) | `IBM_Granite31` / `granite_49k` (`ed944c0b`) | `N` / `N` | (32,8,64,40) | `2026-12-28T02:04:56Z` | `eager` (`OK`) | 32/32/32/32 (`✓`) | **`+1.0764`** |
| `hunyuan_4b` (`tencent/Hunyuan-4B-Instruct`) | `Tencent_Hunyuan` / `hunyuan_120k` (`74186d78`) | `N` / `✓` | (32,8,128,36) | `2026-12-28T02:01:48Z` | `eager` (`OK`) | 32/32/31/32 (`✓`) | **`+1.0958`** |
| `kakaonano_2p1b` (`kakaocorp/kanana-nano-2.1b-instruct`) | `Kakao_nano` / `llama3_tiktoken_128k` (`fcbb5aea`) | `N` / `N` | (24,8,128,32) | `2026-12-28T01:56:43Z` | `eager` (`OK`) | 32/32/32/32 (`✓`) | **`+2.2922`** |
| `llama32_3b` (`unsloth/Llama-3.2-3B-Instruct`) | `Meta_Llama32` / `llama3_tiktoken_128k` (`8ab13920`) | `N` / `N` | (24,8,128,28) | `2026-12-28T01:39:19Z` | `eager` (`OK`) | 32/32/13/32 (`✗`) | **`+0.8995`** |
| `nvidia_minitron_4b` (`nvidia/Llama-3.1-Minitron-4B-Width-Base`) | `NVIDIA_Minitron` / `llama3_tiktoken_128k` (`79e3e522`) | `N` / `N` | (32,8,128,32) | `2026-12-28T02:01:19Z` | `eager` (`OK`) | 32/32/32/32 (`✓`) | **`+0.3484`** |
| `olmo2_1b` (`allenai/OLMo-2-0425-1B-Instruct`) | `AI2_OLMo2` / `olmo2_100k` (`73fd5254`) | `N` / `✓` | (16,16,128,16) | `2026-12-28T01:39:14Z` | `eager` (`OK`) | 32/32/30/3 (`✗`) | **`+3.5454`** |
| `olmo_1b_0724` (`allenai/OLMo-1B-0724-hf`) | `AI2_OLMo1` / `olmo1_50k` (`a094266a`) | `Y` / `N` | (16,16,128,16) | `2026-12-28T01:46:37Z` | `eager` (`OK`) | 32/32/32/25 (`✓`) | **`+1.1830`** |
| `phi35_mini` (`microsoft/Phi-3.5-mini-instruct`) | `Microsoft_Phi35` / `phi3_sp_32k` (`9e2ae3d6`) | `N` / `✓` | (32,32,96,32) | `2026-12-28T01:46:47Z` | `eager` (`OK`) | 32/32/32/32 (`✓`) | **`-0.6280`** |
| `pleias_1p2b` (`PleIAs/Pleias-1.2B-Preview`) | `PleIAs_1p2b` / `pleias_65k` (`9c82340f`) | `N` / `N` | (32,8,64,22) | `2026-12-28T01:42:30Z` | `eager` (`OK`) | 19/19/31/32 (`✗`) | **`+0.5507`** |
| `qwen3_4b` (`Qwen/Qwen3-4B`) | `Alibaba_Qwen3` / `qwen_bpe_151k` (`aeb13307`) | `N` / `N` | (32,8,128,36) | `2026-12-28T02:01:18Z` | `eager` (`OK`) | 32/24/32/32 (`✓`) | **`+1.3201`** |
| `rakuten2_mini` (`Rakuten/RakutenAI-2.0-mini-instruct`) | `Rakuten` / `rakuten_48k` (`bfff7a79`) | `N` / `✓` | (32,8,64,22) | `2026-12-28T01:49:45Z` | `eager` (`OK`) | 32/31/31/25 (`✓`) | **`-0.0761`** |
| `sarashina22_1b` (`sbintuitions/sarashina2.2-1b-instruct-v0.1`) | `SBIntuitions` / `sarashina_102k` (`00829302`) | `Y` / `N` | (16,8,112,24) | `2026-12-28T01:54:46Z` | `eager` (`OK`) | 32/32/32/32 (`✓`) | **`+2.1319`** |
| `smollm2_1p7b` (`HuggingFaceTB/SmolLM2-1.7B-Instruct`) | `HuggingFaceTB_v2` / `smollm2_49k` (`9ca9acdd`) | `N` / `✓` | (32,32,64,24) | `2026-12-28T01:49:07Z` | `eager` (`OK`) | 32/32/32/25 (`✓`) | **`+1.0122`** |
| `stablelm2_1p6b` (`stabilityai/stablelm-2-1_6b-chat`) | `Stability_v2` / `arcade_100k` (`631fbd6e`) | `N` / `✓` | (32,32,64,24) | `2026-12-28T01:39:57Z` | `eager` (`OK`) | 32/32/32/25 (`✓`) | **`+0.0223`** |
| `tinyllama_1p1b` (`TinyLlama/TinyLlama-1.1B-Chat-v1.0`) | `TinyLlama` / `llama2_sp_32k` (`bcd04f0e`) | `N` / `N` | (32,4,64,22) | `2026-12-28T01:40:59Z` | `eager` (`OK`) | 1/0/14/5 (`✗`) | **`+0.5650`** |
| `vikhr_q25_1p5b` (`Vikhrmodels/Vikhr-Qwen-2.5-1.5b-Instruct`) | `Vikhr_Q25` / `qwen_bpe_151k` (`9c5ae00e`) | `N` / `N` | (12,2,128,28) | `2026-12-28T02:09:46Z` | `eager_fp32_attn` (`OK`) | 16/21/32/31 (`✗`) | **`+0.4166`** |
| `yi_6b_chat` (`01-ai/Yi-6B-Chat`) | `01AI_v1` / `yi_64k` (`a13ccc28`) | `Y` / `N` | (32,4,128,32) | `2026-12-28T02:09:46Z` | `eager` (`OK`) | 32/29/32/32 (`✓`) | **`+0.4421`** |
| `zephyr_7b_beta` (`HuggingFaceH4/zephyr-7b-beta`) | `HuggingFaceH4` / `mistral_sp_32k` (`fc4f0bd7`) | `N` / `N` | (32,8,128,32) | `2026-12-28T01:40:58Z` | `eager` (`OK`) | 32/32/32/32 (`✓`) | **`-0.0947`** |
| `phi_2` (`microsoft/phi-2`) | `Microsoft_Phi2` / `gpt2_50k` | — | — | `—` | `ERROR` (unplanned attrition: remote process exited silently during tokenizer check; missing `/tmp/paper27_shards/microsoft__phi-2.json`) | — | — |

*Table 1 Glossary:* `p26 Tok` = `Y` if the model shares an exact `tokenizer.json` SHA-256 with any `#26` checkpoint (`N` otherwise). `NoSameGen` = `✓` if the model shares neither exact `#26` tokenizer SHA-256 nor a pre-flagged same-generation base with `#25/#26` (NOTE: `codellama_7b`, `smollm2_1p7b`, `stablelm2_1p6b`, and `phi35_mini` are sister-generation relatives of historical `llama2_7b`, `smollm3_3b`, `stablelm3_3b`, and `phi4_mini`; excluding them leaves only `G = 3`: `glm_edge_4b`, `hunyuan_4b`, `rakuten2_mini`). `G1_w1 EN×RU /32` cells are `EN__Lat1 / EN__Cyr1 / RU__Lat1 / RU__Cyr1`: `✓` = all `4` cells `≥ 24/32` (passes primary gate), `~` = all `4` cells `≥ 20/32` with `< 24/32` in ≥1 cell (`calm2_7b` only; enters `G = 17` sensitivity row only), `✗` = `< 20/32` in ≥1 cell. `phi_2` (`microsoft/phi-2`) is classified as **unplanned runtime attrition** (`ERROR`: remote process exited silently during tokenizer verification before model load; no shard JSON emitted, no post-hoc substitution), **not** a pre-registered exclusion criterion.

---

## 3. Primary `m = 1` Confirmatory Test & Sensitivity Strata

### Table 2. Primary Rendered-Bank Cluster Test, Uncollapsed Robustness & Exploratory Strata

| Analysis / Stratum (`EN × RU`, static `s=0`, `FP64 KL_full`, `seed = 20270527`, `m = 1`) | `G` | Mean (nats) | Median | `SD` | `pos/neg/tie` | Two-sided `p` (method) | Desc. `10k BCa 95% CI` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Literal `prespec_v2` `tokenizer_sha256` (`m=1`, all 16 unique)** | `16` | **`+0.700897`** | `+0.584004` | `0.8082` | 13/3/0 | **`0.002716`** (`exact_2pow16`) | `[+0.3566, +1.1068]` |
| **Rendered-bank-collapsed (`bank_sorted_hashes_sha256`, `#26` parity)** | `14` | **`+0.693754`** | `+0.869021` | `0.7463` | 11/3/0 | **`0.004883`** (`exact_2pow14`) | `[+0.3186, +1.0697]` |
| Exploratory: `strict_no_p25_p26_tok_or_base_overlap` | `7` | **`+0.344972`** | `+0.262849` | `0.6310` | 5/2/0 | **`0.171875`** (`exact_2pow7`) | `[-0.1052, +0.7467]` |
| Exploratory: `strict_no_sister_gen_families_descriptive_G3` | `3` | **`+0.581859`** | `+0.725890` | `0.5991` | 2/1/0 | **`0.500000`** (`exact_2pow3`) | `[-0.0761, +0.9725]` |
| Exploratory: `strict_no_exact_p26_tok_sha` | `13` | **`+0.573640`** | `+0.348430` | `0.7767` | 10/3/0 | **`0.016846`** (`exact_2pow13`) | `[+0.2107, +1.0320]` |
| Exploratory: `collapse_by_tok_lineage_tag` | `15` | **`+0.659604`** | `+0.725890` | `0.7319` | 12/3/0 | **`0.003784`** (`exact_2pow15`) | `[+0.3248, +1.0374]` |
| Exploratory: `collapse_identical_shapes_hkv_d_l` | `11` | **`+0.691859`** | `+0.725890` | `0.7376` | 9/2/0 | **`0.012695`** (`exact_2pow11`) | `[+0.2919, +1.1179]` |
| Exploratory: `GQA_only_kvh_lt_hq` | `10` | **`+0.926196`** | `+0.901128` | `0.8287` | 8/2/0 | **`0.007812`** (`exact_2pow10`) | `[+0.4752, +1.4643]` |
| Exploratory: `MHA_only_kvh_eq_hq` | `6` | **`+0.325398`** | `+0.181505` | `0.6727` | 5/1/0 | **`0.281250`** (`exact_2pow6`) | `[-0.1556, +0.7957]` |
| Exploratory: `only_unmodified_fp16_eager` *(same set as uncollapsed `G=16`)* | `16` | **`+0.700897`** | `+0.584004` | `0.8082` | 13/3/0 | **`0.002716`** (`exact_2pow16`) | `[+0.3566, +1.1068]` |
| Exploratory: `include_borderline_G1_ge20_of_32` | `17` | **`+0.680400`** | `+0.442119` | `0.7871` | 14/3/0 | **`0.001831`** (`exact_2pow17`) | `[+0.3546, +1.0896]` |
| Exploratory: `all_evaluated_OK_no_gate` | `25` | **`+0.771811`** | `+0.550730` | `0.9270` | 21/4/0 | **`9.50e-05`** (`mc_200k_se0.00002_seed20270552`) | `[+0.4799, +1.2098]` |

*Governance & Interpretation:* Single confirmatory test (`m = 1`, `α = 0.05`, `G_min = 14`, dual-gate `mean > 0 AND p ≤ 0.05`). In JSON, `reject_alpha05_same_dir = false` on non-primary rows is strictly a governance flag convention (not a failed test). Exact continuous `2^G` sign-flip assumes **joint invariance under independent cluster-wise sign reversals under `H_0`** (which can be compromised by shared architectures, training ancestry, or common evaluation templates) and uses magnitudes (`G = 14`, `11/3/0`: exact magnitude-free binomial sign test `p = 0.057373`, descriptive Wilcoxon `p = 0.006714`). All `BCa` intervals are descriptive (`NOT INFERENTIAL`) and unreliable at small `G` (`6–7`). Multiplicity across exploratory strata is uncorrected. Note the exploratory subgroup pattern between **`GQA_only_kvh_lt_hq`** (`G = 10`, mean **`+0.9262`**, `p = 0.007812`) and **`MHA_only_kvh_eq_hq`** (`G = 6`, mean `+0.3254`, `p = 0.281250`) — unequal significance does **not** prove significant inequality (no `GQA × MHA` interaction test performed). Both `strict_no_p25_p26_tok_or_base_overlap` (`G = 7`, mean `+0.3450`, `p = 0.171875`) and the sister-free `G = 3` subset (`+0.5819`, `p = 0.500000`) are non-significant / uninformative.

---

## 4. Static `9`-Arm Panel, `2×2` Simple Effects, Replication Diagnostics & Descriptive Meta-Analysis

### Table 3a. Block-1 Static `s = 0` `9`-Arm Summary (`G = 16` Fresh `G1`-Pass Models)

| Static `s = 0` Arm (`96` prompts/model, `G = 16` fresh `G1`-pass models) | Mean `KL_full` (nats) | Median `KL_full` | Mean `4-Cell Acc` | Mean `retain_frac_kvh` |
| :--- | :---: | :---: | :---: | :---: |
| **`pyramid_kv_shared_502`** | `4.3408` | `3.1403` | `24.41%` | `68.34%` |
| **`inv_pyramid_kv_shared_502`** | `3.9565` | `3.4473` | `22.59%` | `79.40%` |
| **`pyramid_kv_shared_propR_502`** | `3.3479` | `2.4424` | `33.01%` | `78.00%` |
| **`inv_pyramid_kv_shared_propR_502`** | `3.6644` | `3.2065` | `25.46%` | `81.73%` |
| **`pyramid_kv_shared_fixA_502`** | `4.7736` | `3.8193` | `15.23%` | `70.84%` |
| **`shared_layer_502`** | `3.2769` | `2.4091` | `32.94%` | `82.04%` |
| **`per_kv_head_502`** | `6.4550` | `5.7099` | `1.56%` | `64.11%` |
| **`consensus_lam075_w32_avg5_502`** | `3.5584` | `3.4659` | `25.00%` | `84.43%` |
| **`streaming_502`** | `8.9180` | `8.2849` | `0.00%` | `0.00%` |

*Note:* `4-Cell Acc` averages `96` eval prompts per model (`24/cell × 4`). `streaming_502` shows `0.00%` `retain_frac_kvh` (middle-token retention fraction by construction) because it keeps sink (`4`) + recent (`498`) slots only.

### Table 3b. Exact `2×2` Simple Effects & Secondary Contrasts (Exploratory, Uncollapsed `G = 16`)

| `2×2` Simple Effect / Secondary Contrast (Exploratory, uncollapsed `G = 16`) | Mean (nats) | Median | `pos/neg/tie` | `p_signflip_2s` |
| :--- | :---: | :---: | :---: | :---: |
| **`inv_fixedR - pyr_fixedR`** | `-0.3844` | `+0.0951` | 10/6/0 | `0.376709` |
| **`inv_propR - pyr_propR`** | `+0.3165` | `+0.3937` | 11/5/0 | `0.250305` |
| **`pyr_propR - pyr_fixedR`** | `-0.9929` | `-1.0240` | 1/15/0 | `2.44e-04` |
| **`inv_propR - inv_fixedR`** | `-0.2920` | `-0.2702` | 2/14/0 | `0.018890` |
| **`fixA - pyr_fixedR`** | `+0.4328` | `+0.3024` | 9/7/0 | `0.200867` |
| **`fixA - pyr_propR`** | `+1.4257` | `+1.3096` | 16/0/0 | `3.05e-05` |
| **`cons075 - shared`** | `+0.2814` | `+0.0930` | 8/8/0 | `0.236542` |
| **`perhead - shared`** | `+3.1780` | `+3.2129` | 16/0/0 | `3.05e-05` |

*Post-hoc interpretive reading:* Neither direction simple effect is individually distinguishable from zero (`inv_fixedR − pyr_fixedR`: mean `-0.3844`, median `+0.0951`, `10/6` positive, `p = 0.3767`, mean pulled negative by `4` large negatives `kakaonano_2p1b`, `sarashina22_1b`, `qwen3_4b`, `granite31_2b`; `inv_propR − pyr_propR`: `+0.3165`, `p = 0.2503`), yet exact additivity holds: `(+0.3165) − (−0.3844) = +0.7009` and `(−0.2920) − (−0.9929) = +0.7009`. The interaction reflects asymmetric benefit from proportional `R/A` splitting: bottom-heavy PyramidKV improves by **`−0.9929` nats** (`15/16`, `p = 2.44e-04`) versus **`−0.2920` nats** (`14/16`, `p = 0.0189`) on the top-heavy mirror.

### Replication Diagnostics (`Small Telescopes` & Plug-in Normal-Approximate `BF_10`)
- **Small telescopes (`#26` `d_33%`, approximation):** Normal-approx `d_33% = 1.52 × (SD_26 / √17) = 1.52 × (0.9137 / √17) = 0.3368` nats (exact one-sample noncentral-`t` `df = 16` ≈ `1.68 × SE = 0.3723` nats). Point estimates exceed both (`+0.6938` / `+0.7009`), **whereas the descriptive `10k BCa` lower endpoints do NOT exceed `0.372` (`G = 14` lower `+0.3186 < 0.3368`, `G = 16` lower `+0.3566 < 0.372`)**.
- **Plug-in Normal-Approximate Replication `BF_10` (*non-independent diagnostic; uses `#26 H2` alone as prior, NOT pooled `#25/#26`*):**
  $$BF_{10} = \frac{\mathcal{N}(y_{\text{rep}} \mid y_{\text{orig}},\; \mathrm{SE}_{\text{orig}}^2 + \mathrm{SE}_{\text{rep}}^2)}{\mathcal{N}(y_{\text{rep}} \mid 0,\; \mathrm{SE}_{\text{rep}}^2)}$$
  with inputs `y_orig = +0.704137`, `SE_orig = 0.221601` (`#26` `H2` alone, `G = 17`), `y_rep = +0.693754`, `SE_rep = 0.199463` (`#27` rendered-bank `G = 14`), yielding **`BF_10 = 283.18`** (verified in `verify_paper27_numbers.py`). *Caveat:* treats `SE_rep` as known normal (`z`, not `t_{13}`) and ignores sister-lineage & prompt-template dependence between `#26` and `#27`, so it is overconfident relative to a fully dependent Bayesian model.

### Descriptive Cross-Study Context (`#25` / `#26` / `#27` — *Non-Independent; Never Rescues Primary Test*)
- Historical `#25/#26` deduplicated `17`-unit average (averaging `#25` and `#26` within each shared historical family): **`+0.7321` nats** (`SE = 0.2246`).
- Fresh `#27` rendered-bank cluster mean (`G = 14`): **`+0.6938` nats** (`SE = 0.1995`).
- **DerSimonian-Laird `2`-Cohort Synthesis (same pipeline; reduces identically to fixed effects since `τ² = 0`):** `FE/RE mean = +0.7107` nats (`95% CI [+0.4184, +1.0030]`; normal-approx `p` omitted as non-independent), `Q = 0.016` (`df = 1`), `τ² = 0.0000`, `I² = 0.0%` (*uninformative at `k = 2`; `95%` prediction interval is **undefined under the `t_{k-2}` construction** since `df = 0`*).
- **Pooled `model_id`-Deduplicated Analysis Units (`17` historical avg + `14` fresh clusters = `G = 31`, *NOT `31` mutually independent lineages*):** mean **`+0.7148` nats** (`24/7/0`, `mc_200k` descriptive `p < 1e-4`, `seed = 20270558`). Sister generations and `3` exact `#26` tokenizers overlap across cohorts (`sarashina22`, `yi`, `olmo`, `granite`, `qwen`, `kanana/llama3`, `mistral`, `llama2`, `smollm`, `stablelm`, `phi`); therefore this row is descriptive cumulative context only.

---

## 5. Robustness: `LOLO` (Primary `G = 14` Clusters) & `LOTO` (Uncollapsed `G = 16` Models)

- **`LOLO` stability (`G − 1 = 13 < G_min = 14`, descriptive sensitivity):** **`14/14`** folds `p ≤ 0.05`.

| Dropped Cluster (`LOLO`, primary `G = 14` → `13 < G_min`) | `G - 1` | Mean (nats) | Median | `pos/neg/tie` | `p_signflip_2s` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `codellama_7b+1(3c6e31be85e0)` | `13` | `+0.733158` | `+1.012153` | 10/3/0 | `0.006104` |
| `glm_edge_4b` | `13` | `+0.691282` | `+1.012153` | 10/3/0 | `0.009277` |
| `granite31_2b` | `13` | `+0.664322` | `+0.725890` | 10/3/0 | `0.009766` |
| `hunyuan_4b` | `13` | `+0.662830` | `+0.725890` | 10/3/0 | `0.009766` |
| `kakaonano_2p1b+1(7edaf00a6523)` | `13` | `+0.645559` | `+0.725890` | 10/3/0 | `0.009766` |
| `olmo_1b_0724` | `13` | `+0.656120` | `+0.725890` | 10/3/0 | `0.009766` |
| `phi35_mini` | `13` | `+0.795430` | `+1.012153` | 11/2/0 | `0.001709` |
| `qwen3_4b` | `13` | `+0.645577` | `+0.725890` | 10/3/0 | `0.009766` |
| `rakuten2_mini` | `13` | `+0.752973` | `+1.012153` | 11/2/0 | `0.004395` |
| `sarashina22_1b` | `13` | `+0.583126` | `+0.725890` | 10/3/0 | `0.009766` |
| `smollm2_1p7b` | `13` | `+0.669262` | `+0.725890` | 10/3/0 | `0.009766` |
| `stablelm2_1p6b` | `13` | `+0.745407` | `+1.012153` | 10/3/0 | `0.005127` |
| `yi_6b_chat` | `13` | `+0.713111` | `+1.012153` | 10/3/0 | `0.006104` |
| `zephyr_7b_beta` | `13` | `+0.754402` | `+1.012153` | 11/2/0 | `0.004395` |

| Dropped Tokenizer Lineage (`LOTO`, uncollapsed `G = 16`) | `G_rem` | Mean (nats) | `p_signflip_2s` |
| :--- | :---: | :---: | :---: |
| `arcade_100k` | `15` | `+0.746140` | `0.002869` |
| `codellama_sp_32k` | `15` | `+0.730100` | `0.003662` |
| `glm_59k` | `15` | `+0.699231` | `0.005310` |
| `granite_49k` | `15` | `+0.675866` | `0.005432` |
| `hunyuan_120k` | `15` | `+0.674572` | `0.005432` |
| `llama2_sp_32k` | `15` | `+0.740946` | `0.003174` |
| `llama3_tiktoken_128k` | `14` | `+0.612412` | `0.007568` |
| `mistral_sp_32k` | `15` | `+0.753935` | `0.002319` |
| `olmo1_50k` | `15` | `+0.668757` | `0.005432` |
| `phi3_sp_32k` | `15` | `+0.789493` | `5.49e-04` |
| `qwen_bpe_151k` | `15` | `+0.659620` | `0.005432` |
| `rakuten_48k` | `15` | `+0.752696` | `0.002441` |
| `sarashina_102k` | `15` | `+0.605496` | `0.005432` |
| `smollm2_49k` | `15` | `+0.680147` | `0.005432` |
| `yi_64k` | `15` | `+0.718149` | `0.004211` |

---

## 6. Limitations, Verification & Governance
1. **Static `s = 0`, `EN × RU` & Lineage Scope:** Replicates `#25 H1` / `#26 H2` identically (dense `2D` `K = 502`, static `s = 0`, `EN × RU` only, `Tesla T4` `FP16`). Does not test multi-step rollout or `K ≥ 2048` memory regimes, and both `strict_no_p25_p26_tok_or_base_overlap` (`G = 7`, `p = 0.171875`) and sister-free `G = 3` (`p = 0.500000`) are non-significant / uninformative.
2. **Preprint Disclosure & Zero Code Drift:** Self-deposited on CERN Zenodo (`CC-BY-4.0`); **not peer-reviewed**. Strictly zero edits to `omri/` package code (frozen at `OMRI v1.3.2`, `10.5281/zenodo.25680366`, bundle SHA-256 `6ae4ae04320cac82e6728fcf950c069e65eb3b5ea5739fb77c3e6e67b3d5a724`) and author declaration of zero touches to external Arkon repositories.
3. **1-Click Reviewer Verification:** Download deposit files and run `python verify_paper27_numbers.py` (pure NumPy, `< 2 s`; verifies `prespec_v2` SHA-256, timestamp ordering, `pip_freeze` homogeneity, every rendered-bank cluster DiD, `exact_2pow14` sign-flip `p`, exact binomial sign test, `16` unique `tokenizer_sha256`s, and `BF_10`).

---

*Released as Standalone Preprint `#27` on CERN Zenodo (`CC-BY-4.0` paper/data; frozen `OMRI v1.3.2` `Apache-2.0` software).*

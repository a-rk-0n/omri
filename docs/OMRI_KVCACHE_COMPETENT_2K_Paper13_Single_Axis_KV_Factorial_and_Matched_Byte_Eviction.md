# OMRI-KVCACHE-COMPETENT-2K: Exploratory Isolation of Key-Axis Sensitivity in `KIVI` via a `2×2` Single-Axis KV-Cache Quantization Factorial and Nominal Matched-Byte Token Eviction Across 19 Open-Weight Models (`G = 15` Lineages)

**Author:** Mike Mantush ([ORCID `0009-0004-8539-6661`](https://orcid.org/0009-0004-8539-6661)), Arkon Research  
**Software Suite:** `OMRI` (`Open LLM MRI`) `v1.1.8` (`omri/instruments/kv_competent_mri.py`, `49` Python modules, `21/21` unit tests via `tests/test_omri_suite.py`, `Apache-2.0`)  
**Permanent Concept DOI:** [`10.5281/zenodo.25320884`](https://doi.org/10.5281/zenodo.25320884) · **Previous Version (`v1.1.7`, Preprint #12):** [`10.5281/zenodo.25478027`](https://doi.org/10.5281/zenodo.25478027) · **Website:** https://a-rk-on.github.io/#section-omri  
**Artifact Hashes (SHA-256):** Empirical JSON `01b9567c1944230e…` · Sensitivity JSON `1cf31f84384b64d2…` · Internal Pre-Spec `5c8446c67b383ada…` · Tokenizer/SWA Audit `ee99b1908762bc50…` · Source Bundle `29a032c938672734…`  
**Epistemic Principle:** `Science ≈ Result(Criticism) | Honesty, Reproducibility, Openness`

> **Publication Status Disclosure:** This is a **self-deposited scientific preprint** (`CC-BY-4.0` manuscript/datasets; `Apache-2.0` code). It has **not** undergone external journal or conference peer review. Design choices were logged via a 9-model multi-vendor Design Consilium (`9–0` unanimous `VOTE: A`, SHA-256 `106812c00c2deb8b…`) and internally pre-specified locally (`5c8446c67b383ada…`) prior to GPU execution — **not** via an external OSF/AsPredicted timestamped registration. **Four** pilot/implementation amendments (3 pre-compression pilot amendments + 1 post-prespec `DynamicCache` compaction bugfix during the sweep; Section 2.5) are disclosed upfront. Automated multi-model adversarial Consilium audits do not constitute academic peer review.

---

## Abstract

In Preprint #12 (`OMRI-KVCACHE-FRACTURE`, `v1.1.7`, `10.5281/zenodo.25478027`), reversing both axes of `KIVI-INT4` (from per-channel Keys / per-token Values to per-token Keys / per-channel Values) produced a `19.6×` KL-divergence spike at `T ≈ 224` tokens, leaving Key vs. Value axis responsibility entangled. Here we introduce **`OMRI-KVCACHE-COMPETENT-2K`** (`OMRI v1.1.8`), evaluating **`19` open-weight models (`G = 15` convenience-cohort lineages; `31,505` deterministic `Tesla T4` forward calls; `max chain_err = 8.882e-15` nats; `max VRAM = 11.835 GiB`; `0.0` no-op drift on `G_0kv = 2`)** on a balanced 4-shot active-selector revision protocol (`Hamming == 1`, `ΔL == 0`) with: (i) a **complete `2×2` single-axis quantization factorial** (`Q00` `K_ch+V_tok`, `Q10` `K_tok+V_tok`, `Q01` `K_ch+V_ch`, `Q11` `K_tok+V_ch`) plus **bitwise-untouched single-axis controls** (`k_only4`, `v_only4`); and (ii) **nominal full-history matched-byte eviction** (`StreamingLLM`, `H2O`, `SnapKV` at `LATE`; `StreamingLLM` and `SnapKV` only at `EARLY`), matching `evict_bytes <= kivi_bytes` in each model's **own storage dtype (including metadata dtype!)**: exact **`byte_slack = 0/0` B/layer on `16/17` attention-bearing models** (`15` `BF16` models `D ∈ {64,128}`: `182/512` and `502/1536` tokens; `1` `FP32` `gemma-3-1b-pt`† nominal ledger: `122/512` and `314/1536` tokens — physically generous by `1.82×` model-wide / `2.14×` per sliding layer (`1.00×` per full layer) analytical cache-byte budget at `T=1536`, Section 2.3!), and **`0/8,192` B/layer (`0.17%`, `173/473` tokens)** on `pythia-2.8b` (`BF16`, `D = 80`, per-head `g_v = 80` fallback).

- **Class III (Upfront Downgrade & Null Endpoints):** Only **`1/19` models** (`microsoft/Phi-4-mini-instruct`★, `gate = 50/64` & `46/64`) cleared the dual-length `>= 45/64 (70.3125%)` competence gate, triggering **`DOWNGRADED_DESCRIPTIVE_LT7_LINEAGES`** (`|G_comp| = 1 < 7`). **No confirmatory family exists.** Applied descriptively to unconditional `G_kv = 10` (which **includes** `phi4_longrope`), `Holm(3)` on contrastive margin `ΔS` rejects **`0/3`** (`H1 Q10−Q00 = 0.714844`, `H2 Q01−Q00 = 0.287109`, `H3 SnapKV−Q00 = 0.714844`). Intersection-union `TOST` (`±0.10 nats`, `±3.0 pp`) returns **`INCONCLUSIVE_OR_NON_EQUIVALENT`** on `G_kv = 10` (`ΔAcc` `90% CI [-3.20, +1.43] pp` crosses `-3.0 pp`), while `G_kv+hyb = 13` at `T=1536 LATE` returns raw software `EQUIVALENT` only at a **non-robust knife-edge** (`ΔAcc CI90 [-2.96, +0.63] pp, p = 0.0493`, flipping to `INCONC.` on `ex-LFM2` and `merged-Qwen` (and pure-KV `G_kv` ex-`gemma3`† is `INCONC.`, Table 3) — do **not** read as robust equivalence). Behavioral `ΔAcc (Q10 - Q00)` on `G_kv = 10` is non-significant (`-4.19 pp`, `4+/5-/1t`, `k_2s = 432/1024`, `p = 0.4219`).
- **Class II (Exploratory Full-Vocab `KL` — Key-Axis Asymmetry, Length-Dependent Bitwise Control):** All two-sided `2^G` sign-flip `KL_full` tests are **exploratory** (exact *conditional on independence and sign-symmetry*, no post-hoc FWER claimed; 8 displayed 6-d.p. vectors in Appendix B, full-precision JSON archived). At **`T_long = 1536 LATE`**, flipping only Keys (`Q10 - Q00`) increases `KL_full` on **`10/10` `G_kv` lineages** (`mean = +0.6025`, `median = +0.0358` nats, `k_2s = 2/1024, p = 0.001953` — minimum attainable `p` for `10/10` same-sign; Student-`t` `CI90 [-0.26, +1.47]` crosses `0` due to `Qwen2.5` skew, though variance-stabilized `log(KL_Q10/KL_Q00)` is also `10/10`, `mean = +1.684, med = +1.259, k_2s = 2/1024`), vs. `Q01 - Q00` (`V`-axis: `mean = +0.0069`, `median = +0.0054` nats, `34/1024`, **`6.66×` median-of-contrast ratio** and `87.3×` outlier-driven mean ratio). Bitwise `k_only4 - v_only4` provides complementary evidence at **`T = 1536 LATE`** (`10/10` `G_kv`, `2/1024`; `13/13` `G_kv+hyb`, `2/8192`; `16/17` models; lineage-averaged median `K`-share `74.45%` on `G_kv=10`, `76.26%` on `G_kv+hyb=13`, model-level `76.64%` on `17` models), **but is non-significant at `T = 512 LATE`** (`G_kv`: `254/1024, p = 0.2480`; `G_kv+hyb`: `434/8192, p = 0.0530`).
- **Class II (Exploratory Regime Reversal Under Nominal Matched Bytes):** `KIVI-INT4` yields lower `KL_full` than `SnapKV`, `H2O`, and `StreamingLLM` on `10/10` `G_kv` lineages at **`T = 512 LATE`** (`182/512` tokens, `2/1024`; competent `Phi-4`★: `Q00 = 0.010374` / `75.0%` vs `H2O = 5.000936` / `0.0%`, `482.1×` unrounded) and lower than **`StreamingLLM` and `SnapKV`** (`H2O` **not tested**) at **`T = 1536 EARLY`** (`16` twins, `10/10` `G_kv`, `13/13` `G_kv+hyb`). At **`T = 1536 LATE`**, the `G_kv = 10` null is driven by one gate-failing `FP32`/`SWA` outlier (`gemma-3-1b-pt`†, `gate = 0/64 & 4/64`, `native = 1.6%`, `SnapKV KL = 4.7881` vs `Q00 = 0.0109`, even though nominal eviction was allocated **`1.82×` more model-wide analytical cache bytes (`2.14×` per sliding layer, `1.00×` per full layer)** than physical `SWA` `KIVI`!); excluding `gemma-3`† (`G = 9`), `H2O` beats `Q00` on `8/9` (`4/512, p = 0.007812`) and `SnapKV` yields `7` wins / `2` losses (`Falcon3`: `+3.14e-7`, `Phi-4`: `+0.00219`; `k_2s = 8/512, p = 0.015625`).

---

## 1. Scientific Motivation & Experimental Questions

Preprint #12 (`OMRI-KVCACHE-FRACTURE`) left three scientific ambiguities unresolved:
1. **Axis Entanglement (`K` vs. `V`):** Comparing `KIVI-INT4` (`K_ch + V_tok`) against full reversal (`K_tok + V_ch`) flips both axes simultaneously. Does Key per-channel quantization alone drive the distortion spike (Liu et al., 2024)?
2. **Matched-Byte Eviction vs. Quantization:** Choosing between `KIVI-INT4` and token eviction (`StreamingLLM`, Xiao et al., 2024; `H2O`, Zhang et al., 2023; `SnapKV`, Li et al., 2024) requires accounting for scale/zero-point metadata precision, `r = 32` residual tails, non-divisible head dimensions (`D = 80`), and sliding-window physical residency.
3. **Baseline Competence & Floor Effects:** Unprimed prompts at `T ≈ 224` kept small models near chance, attenuating contrastive log-odds margin `S = log P(V_stale) - log P(V_updated)`.

`OMRI-KVCACHE-COMPETENT-2K` addresses these inside `omri/instruments/kv_competent_mri.py` (`OMRI v1.1.8`), downgrading automatically whenever `< 7` independent lineages clear the dual-length native competence gate.

---

## 2. Methodology & Internal Pre-Specification

### 2.1 Balanced 4-Shot Active-Selector Revision Protocol
Each item binds two single-token records (`Record A: <V_stale>`, `Record B: <V_updated>`, balanced across `A`/`B`) followed by a balanced 4-shot exemplar block (`2` `A`, `2` `B`, disjoint pools) and a selector query (`Hamming == 1`, `ΔL == 0`, exact `Counter` multiset outside the patched selector token). *Semantic scope:* **selector-conditioned active-record selection/revision**, **not** chronological overwrite.

- **Disjoint splits:** `n_gate = 32` twins (`64` q) govern the competence gate **separately** from `n_eval = 32` twins (`64` q) reported as `Nat Acc` in Table 1A (e.g., `Llama-3.2-3B`: gate `39/64` short & `32/64` long vs `eval_long_late` native `56.2%`).
- **`T_short = 512 LATE`:** `t_quant = 480`, `r = 32`; filler placed before the 4-shot block.
- **`T_long = 1536 LATE`:** `t_quant = 1504`, `r = 32`; all active facts remain inside `gemma-3-1b-pt`†'s `sliding_window = 512`.
- **`T_long = 1536 EARLY` (exploratory):** `16` twins (`32` q), facts at offset `~160` (`> 1,280` tok before query); evaluates **4 arms only**: `native`, `Q00_kivi4`, `evict_streaming`, `evict_snapkv` (**`H2O` NOT run on `EARLY`**).

### 2.2 Complete `2×2` Single-Axis KV Factorial & Bitwise Controls
On prefix `[0, t_quant)` (tail `[t_quant, T)` bitwise `torch.equal` to native), `(bits = 4, group_size = 32, residual_len = 32)`: `Q00_kivi4` (`K_ch+V_tok`), `Q10_both_tok4` (`K_tok+V_tok`), `Q01_both_ch4` (`K_ch+V_ch`), `Q11_rev4` (`K_tok+V_ch`), bitwise-untouched `k_only4` (`V` cloned verbatim) / `v_only4` (`K` cloned verbatim), and `Q00_kivi2` (`INT2`). Note that **`pythia-2.8b` (`D = 80`, `80 % 32 != 0`) uses per-head grouping `g_v = 80`** on per-token axes (`g_v = group_size if D % group_size == 0 else D` in `omri/recipes/kivi_snapkv.py:127` and `kv_competent_mri.py:164`), so its per-token quantizer is **not** identical to the other `16` `D ∈ {64,128,256}` models. All `17/17` attention models asserted `torch.equal` on untouched axis tensors; `G_0kv = 2` asserted exact `0.0` no-op drift.

### 2.3 Exact Per-Layer Matched-Byte Eviction Parity (Nominal vs. Physical `SWA` Ledgers)
`compute_kivi_exact_byte_budget` (`omri/recipes/kivi_snapkv.py:97–144`) charges `b_native` bytes per element (`2` B `BF16`, `4` B `FP32`) for **both** the residual tail **and** `(scale, zero_point)` metadata (`2 × b_native` B per group!). Full-precision token cost is **`bpt = 2 · H_kv · D · b_native` B/tok/layer** (`1,024–16,384` B/tok/layer; `17/17` exact match in Appendix A), with `k_keep = floor(kivi_bytes / bpt)` and **`byte_slack = kivi_bytes - k_keep · bpt >= 0` B/layer**:

- **`15` `bfloat16` models with `D ∈ {64, 128}`:** `keep_tokens = 182/512` (`35.55%` retained, `5.6875` eff. bits/elem) and `502/1536` (`32.68%` retained, `5.2292` eff. bits/elem), **`byte_slack = 0/0` B/layer**. *(Note: `T=512` is tighter in **absolute** token capacity, **not** retention percentage — `35.55% > 32.68%`!)*
- **`EleutherAI/pythia-2.8b`‡ (`bfloat16`, `H_kv=32, D=80`, `g_v=80`, `bpt = 10,240`):** `T=512` → `kivi_bytes = 1,771,520` B/layer (`meta = 215,040` B), **`keep = 173`, `slack = 0` B/layer** (`5.4062` eff. bits/elem). `T=1536` → `kivi_bytes = 4,851,712` B/layer (`meta = 673,792` B), **`keep = 473`, `slack = 8,192` B/layer (`0.1688%`, `262,144` B across `32` layers)** because `4,851,712 / 10,240 = 473.8` floors to `473`. Per-head `g_v = 80` reduces V metadata below `g = 32` (`4.9354` eff. bits/elem incl. tail vs `5.2292`).
- **`unsloth/gemma-3-1b-pt`† (`float32`, `H_kv=1, D=256`, **`FP32` metadata!** `bpt = 2,048`):**
  - *Nominal full-history ledger (used for `keep = 122/314`):* `T=512` → `249,856` B/layer (`meta = 61,440` B FP32, `keep = 122`, `slack = 0`); `T=1536` → `643,072` B/layer (`meta = 192,512` B FP32, `keep = 314`, `slack = 0`; `26 × 643,072 = 16,719,872` B model-wide).
  - *Physical `SWA` ledger (explicit `22` sliding + `4` full disclosure):* At `T=1536`, the `22` sliding layers physically hold `T_phys = 511` tokens (`t_quant = 448, r_keep = 63`, `301,056` B/layer, `keep = 147`), giving model-wide physical `KIVI` = **`9,195,520` B** (`22×301,056 + 4×643,072`) vs `16,719,872` B (`26 × 314 × 2,048`) for nominal eviction — meaning **nominal eviction was allocated `1.82×` more model-wide analytical cache bytes (`2.14×` per sliding layer, `1.00×` per full layer) than physical `SWA` `KIVI`**, yet still collapsed (`SnapKV KL = 4.7881` vs `Q00 = 0.0109`).

*Note:* Parity is analytical (`fake-QDQ` tensor ledger, not fused CUDA VRAM measurements). Eviction policies run strictly under `attn_implementation="eager"` (`output_attentions is not None`, finite row-sum `≈ 1`, `DEGENERATE_BASELINE == False`): **`StreamingLLM`** (`sink_keep = 4` + recent), **`H2O`** (`sink_keep = 4`, `recent = max(32, (k_keep-4)//2)`, top cumulative query-attention heavy hitters), and **`SnapKV`** (`sink_keep = 4`, trailing `obs_window = 32` pooled via **`avg_pool1d(kernel_size=5)`**, `recent = (k_keep-4)//2`).

### 2.4 Statistical Design, Assumptions, Downgrade Rule & `TOST`
- **Lineage aggregation:** Convenience cohort (`G = 15`: `G_kv = 10`, `G_hyb = 3`, `G_0kv = 2`). Multi-model families (`qwen25` ×3, `qwen3` ×2, `granite4_hybrid` ×2) are **arithmetic-mean averaged within family first** before computing cross-lineage means, medians, ratios, or `K`-shares (`family_mean(KL_ko) / (family_mean(KL_ko) + family_mean(KL_vo))`). Factorial `K` and `V` main effects multiply the **sum** of the two simple effects by `0.5` (`0.5·[(Q10−Q00)+(Q11−Q01)]` and `0.5·[(Q01−Q00)+(Q11−Q10)]`); **`K×V` interaction uses `0.5 × DiD = 0.5 · ((Q00 + Q11) - (Q10 + Q01))`** (half the conventional unnormalized DiD).
- **Exact `2^G` magnitude-weighted sign-flip tests:** Valid under **independence and marginal symmetry** (joint coordinatewise sign invariance of lineage contrasts `d_i` around `0`), enumerating all `2^G` flips `(±1)^G · d_i` with tolerance `1e-12 · max(1, ∑|d_i|)` (`kv_competent_mri.py`, `229d`). Note that for `10/10` same-sign vectors, `k_2s = 2/1024 (p = 0.001953)` is the minimum attainable two-sided value and is equivalent to an exact sign test (cannot distinguish uniform mild effects from outlier-driven skew); we therefore also report Student-`t` CIs and variance-stabilized `log(KL_Q10/KL_Q00)`.
- **Competence gate & downgrade:** `|G_comp| = 1 < 7` triggers `DOWNGRADED_DESCRIPTIVE_LT7_LINEAGES`. **No confirmatory family exists.** `Holm(3)` (verified step-down monotone cap: `3×0.095703 = 0.287109`, `2×0.357422 = 0.714844`, `max(0.714844, 0.392578) = 0.714844`) and all `KL_full` tests are strictly **descriptive/exploratory** (`0` post-hoc FWER claimed).
- **Intersection-union `TOST` (Schuirmann, 1987):** Declares `EQUIVALENT` for `Q00_kivi4` vs `native` **only** if both `ΔS` (`±0.10` nats) and `ΔAcc` (`±3.0` pp) satisfy: (1) `90%` paired Student-`t` CI strictly inside `[-margin, +margin]`, AND (2) exact one-sided boundary-shifted sign-flip tests (`d_i + margin > 0` and `d_i - margin < 0`, inclusive `>=`/`<=` tails) give `p_tost_max < 0.05`. Because accuracy discretization is `1.5625` pp (`LATE`) and `3.125` pp (`EARLY > ±3.0 pp`), near-boundary and `EARLY` verdicts are explicitly flagged.
- **Ordinary `LOFO-CV` Ridge (`λ = 1.0` fixed):** Fold-local `z`-standardization, unpenalized intercept (training target mean), equal lineage weight, and **baseline-relative `Q²_OOF = 1 - ∑(y_i - ŷ_i)² / ∑(y_i - ȳ_{-i})²`** (forcing `B0 ≡ 0` and `Spearman ρ ≡ -1.000*` identically by construction). Vacuous `n_cal = 5` nested conformal calibration is dropped.

### 2.5 Four Pilot & Implementation Amendments (Fully Disclosed)
1. **Amendment 1 (pre-compression, `dtype`):** `Qwen2.5-1.5B-Instruct` T4 probe caught `transformers 5.24` **`eager + float16` `NaN` overflow at `T >= 495`**. All **`16` `bfloat16`** attention models (`12` `transformer_kv` + `4` `hybrid_ssm_attn`) ran `eager + bfloat16`; `gemma-3-1b-pt`† stayed native `FP32` (`22` sliding + `4` full); `G_0kv = 2` stayed `FP16`.
2. **Amendment 2 (pre-compression, `LATE` filler placement):** `Qwen2.5-1.5B-Instruct` native-only pilot (`short = 48/64`, `long = 35/64`) moved neutral `Notes:` padding before the 4-shot block on `LATE` splits.
3. **Amendment 3 (pre-compression, diverse archival filler — selection-on-outcome disclosure):** Monotonous `" ok" * N` padding collapsed `Qwen2.5-1.5B-Instruct` native `long_late` gate to `5/64`; diverse neutral archival log lines (`[e000] telemetry->broker nominal.`) lifted it to `39/64` (`eval_long_late` `7.8% → 65.6%`, `eval_long_early` `6.2% → 84.4%`). *Risk:* `Qwen2.5-1.5B-Instruct` enters the evaluated cohort (zero compressed-arm logits were inspected prior to Amendment 3). Standalone CPU tokenizer audit (`ee99b1908762…`) ran before Amendment 3; live GPU scripts (`229`/`229b`/`229c`) re-verified `ΔL == 0` and `all_eval_facts_flushed` on all `19` tokenizers afterward.
4. **Amendment 4 (post-prespec during sweep, cache compaction bugfix):** To fix `transformers 5.24` eviction-arm crashes (`gemma-3`† `DynamicSlidingWindowLayer` stale `cumulative_length`, `pythia-2.8b`‡ `DynamicCache` `deepcopy` error, `Phi-4-mini-instruct`★ `188 vs 518` mask mismatch), scripts `229b`/`229c` rebuilt a fresh `DynamicCache` per evicted arm passing `cache_position = [kept_uni..]` and original `position_ids = [t_len..]`. Occurs after prespec SHA `5c8446c6…`; zero change to `native` or `Q00..Q11`.

---

## 3. Empirical Results (`19` Models, `G = 15` Lineages, `31,505` Forward Calls)

### 3.1 Table 1A — Complete `2×2` Single-Axis KV Factorial & Bitwise Controls (`T_long = 1536 LATE`, `17` Attention Models)
*Symbols:* `★` = sole dual-gate competent model (`>=45/64` both); `†` = native `FP32` `SWA=512` (`22` sliding + `4` full); `‡` = `pythia-2.8b` (`D=80`, per-head `g_v=80`). Parentheses show **`Acc%`** under `Q00` and **ratio vs `Q00` (`×`, computed from pre-rounding floats!)** under `Q10`/`Q01`. `Gate (S/L)` = disjoint `gate` split (`64` q); `Nat Acc` = `eval` split (`64` q).

| Model | Str. | Gate (`S/L` of 64) | Nat `Acc` | `Q00`: `KL` (`Acc%`) | `Q10`: `KL` (`Q10/Q00`) | `Q01`: `KL` (`Q01/Q00`) | `Q11`: `KL` | `k_only4`: `KL` | `v_only4`: `KL` | `K`-sh. (bitw.) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `gemma-3-1b-pt†` | `KV` | `0/4` | `1.6%` | `0.0109` (`1.6%`) | `0.0398` (`3.67×`) | `0.0101` (`0.93×`) | `0.0382` | `0.0079` | `0.0021` | `79.2%` |
| `Llama-3.2-3B` | `KV` | `39/32` | `56.2%` | `0.0132` (`50.0%`) | `0.0297` (`2.25×`) | `0.0207` (`1.57×`) | `0.0386` | `0.0137` | `0.0051` | `72.6%` |
| `Qwen2.5-3B` | `KV` | `5/13` | `23.4%` | `0.0368` (`20.3%`) | `0.5846` (`15.87×`) | `0.0377` (`1.02×`) | `1.0079` | `0.0301` | `0.0063` | `82.8%` |
| `Falcon3-3B-Base` | `KV` | `36/29` | `48.4%` | `0.0059` (`42.2%`) | `0.0200` (`3.38×`) | `0.0092` (`1.55×`) | `0.0193` | `0.0045` | `0.0018` | `71.1%` |
| `pythia-2.8b‡` | `KV` | `20/9` | `25.0%` | `0.1297` (`23.4%`) | `0.8025` (`6.19×`) | `0.1246` (`0.96×`) | `0.8662` | `0.1215` | `0.1023` | `54.3%` |
| `Phi-4-mini-instruct★` | `KV` | `50/46` | `73.4%` | `0.0188` (`71.9%`) | `0.0613` (`3.27×`) | `0.0388` (`2.07×`) | `0.0669` | `0.0139` | `0.0065` | `68.3%` |
| `Qwen2.5-1.5B` | `KV` | `19/26` | `35.9%` | `0.0223` (`32.8%`) | `6.1787` (`277.26×`) | `0.0289` (`1.30×`) | `6.3545` | `0.0215` | `0.0066` | `76.6%` |
| `Qwen2.5-1.5B-Instruct` | `KV` | `35/39` | `65.6%` | `0.0433` (`59.4%`) | `7.7636` (`179.38×`) | `0.0415` (`0.96×`) | `8.6343` | `0.0368` | `0.0099` | `78.8%` |
| `SmolLM2-1.7B` | `KV` | `24/8` | `12.5%` | `0.0109` (`18.8%`) | `0.0356` (`3.28×`) | `0.0220` (`2.02×`) | `0.0431` | `0.0092` | `0.0029` | `76.3%` |
| `stablelm-2-1_6b` | `KV` | `30/30` | `40.6%` | `0.0207` (`42.2%`) | `0.1101` (`5.33×`) | `0.0355` (`1.72×`) | `0.1127` | `0.0201` | `0.0048` | `80.7%` |
| `OLMo-2-0425-1B` | `KV` | `11/10` | `20.3%` | `0.0138` (`23.4%`) | `0.0163` (`1.19×`) | `0.0299` (`2.18×`) | `0.0243` | `0.0105` | `0.0027` | `79.8%` |
| `Qwen3-0.6B-Base` | `KV` | `16/7` | `10.9%` | `0.0263` (`12.5%`) | `0.5212` (`19.80×`) | `0.0332` (`1.26×`) | `0.5930` | `0.0212` | `0.0070` | `75.3%` |
| `Qwen3-0.6B` | `KV` | `4/2` | `6.2%` | `0.0308` (`4.7%`) | `0.1859` (`6.03×`) | `0.0241` (`0.78×`) | `0.1807` | `0.0107` | `0.0154` | `40.9%` |
| `granite-4.0-h-350m` | `HYB` | `33/29` | `42.2%` | `0.1322` (`40.6%`) | `0.3372` (`2.55×`) | `0.2235` (`1.69×`) | `0.4979` | `0.1335` | `0.0052` | `96.2%` |
| `granite-4.0-h-1b` | `HYB` | `30/27` | `40.6%` | `0.0671` (`39.1%`) | `0.3269` (`4.87×`) | `0.0566` (`0.84×`) | `0.3905` | `0.0590` | `0.0083` | `87.7%` |
| `Zamba2-1.2B` | `HYB` | `2/21` | `32.8%` | `0.0165` (`28.1%`) | `0.0332` (`2.01×`) | `0.0140` (`0.85×`) | `0.0329` | `0.0125` | `0.0034` | `78.6%` |
| `LFM2-1.2B` | `HYB` | `5/0` | `0.0%` | `0.1223` (`0.0%`) | `0.1190` (`0.97×`) | `0.0922` (`0.75×`) | `0.1085` | `0.0459` | `0.0316` | `59.2%` |

All `13/13` `transformer_kv` models show `Q10 > Q00` (`1.19×` to `277.26×`, model-level median `5.33×`, lineage-averaged median `3.52×`). Bitwise `k_only4 > v_only4` holds on `16/17` models (exception: `Qwen3-0.6B`, `0.0107` vs `0.0154`, though `Q10/Q00 = 6.03×`). Hybrid exception: `LFM2-1.2B` (`Q10/Q00 = 0.97×`, `0%` baseline). Bitwise `K`-share medians: **`74.45%`** (`G_kv=10` lineages), **`76.26%`** (`G_kv+hyb=13` lineages — coincides at `2 d.p.` with the `13` pure-KV model median **`76.26%`**!), and **`76.64%`** (`17` models).

### 3.2 Table 1B — Nominal Matched-Byte Eviction vs. `KIVI-INT4` (`17` Attention Models)
*Format:* `Q00 / Streaming / H2O / SnapKV` mean `KL` (nats). `Keep (S/L)`: retained tokens (`16/17` have `byte_slack = 0/0` B/layer; `pythia-2.8b`‡ has `0/8,192` B/layer `0.17%`; `gemma-3`† uses nominal `1536`-tok ledger, `1.82×` model-wide / `2.14×` sliding-layer analytical byte headroom). `EARLY`: `16` exploratory twins (`H2O` **not run**).

| Model | `Keep (S/L)` | `T=512 LATE` (`Q00 / Str / H2O / Snap`) | `T=1536 LATE` (`Q00 / Str / H2O / Snap`) | `1536 Q00_kivi2` (`Acc`) | `EARLY` Nat `Acc` | `T=1536 EARLY` (`Q00 / Str / Snap`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `gemma-3-1b-pt†` | `122/314` | `0.0091` / `12.0594` / `1.1991` / `9.0697` | `0.0109` / `0.0294` / `0.5446` / `4.7881` | `0.3269` (`1.6%`) | `6.2%` | `0.0103` / `5.1669` / `3.1564` |
| `Llama-3.2-3B` | `182/502` | `0.0109` / `0.3776` / `2.9949` / `4.3014` | `0.0132` / `0.0267` / `0.0059` / `0.0050` | `0.2441` (`37.5%`) | `6.2%` | `0.0326` / `8.9281` / `1.8541` |
| `Qwen2.5-3B` | `182/502` | `0.0274` / `1.3297` / `2.1609` / `3.6230` | `0.0368` / `0.3555` / `0.0097` / `0.0164` | `0.5675` (`26.6%`) | `53.1%` | `0.0300` / `7.2035` / `0.9783` |
| `Falcon3-3B-Base` | `182/502` | `0.0052` / `0.8248` / `2.2070` / `3.2043` | `0.0059` / `0.0161` / `0.0077` / `0.0059` | `0.2159` (`10.9%`) | `6.2%` | `0.0082` / `5.5865` / `0.3481` |
| `pythia-2.8b‡` | `173/473` | `0.1164` / `1.5950` / `3.8177` / `5.8979` | `0.1297` / `0.2854` / `0.1169` / `0.1011` | `0.4377` (`26.6%`) | `34.4%` | `0.0928` / `6.7571` / `0.5275` |
| `Phi-4-mini-instruct★` | `182/502` | `0.0104` / `0.1957` / `5.0009` / `4.4602` | `0.0188` / `0.0107` / `0.0142` / `0.0210` | `0.8999` (`42.2%`) | `9.4%` | `0.0090` / `8.2503` / `1.9365` |
| `Qwen2.5-1.5B` | `182/502` | `0.0137` / `0.8763` / `3.6309` / `2.2145` | `0.0223` / `0.1360` / `0.0596` / `0.0169` | `0.5136` (`25.0%`) | `15.6%` | `0.0098` / `4.1846` / `0.6921` |
| `Qwen2.5-1.5B-Instruct` | `182/502` | `0.0628` / `1.2399` / `9.1525` / `6.2776` | `0.0433` / `0.0904` / `0.0080` / `0.0243` | `1.2185` (`50.0%`) | `84.4%` | `0.0258` / `11.2659` / `6.8300` |
| `SmolLM2-1.7B` | `182/502` | `0.0210` / `0.3502` / `2.7035` / `7.4860` | `0.0109` / `0.0086` / `0.0040` / `0.0038` | `0.7730` (`31.2%`) | `9.4%` | `0.0453` / `9.5149` / `5.7691` |
| `stablelm-2-1_6b` | `182/502` | `0.0160` / `0.4538` / `3.3630` / `4.1856` | `0.0207` / `0.0214` / `0.0101` / `0.0115` | `0.6647` (`21.9%`) | `25.0%` | `0.0191` / `4.8968` / `2.4377` |
| `OLMo-2-0425-1B` | `182/502` | `0.0224` / `2.5027` / `1.3859` / `4.9106` | `0.0138` / `0.1633` / `0.0044` / `0.0054` | `1.0194` (`14.1%`) | `31.2%` | `0.0089` / `3.9808` / `0.2582` |
| `Qwen3-0.6B-Base` | `182/502` | `0.0124` / `1.0026` / `1.7594` / `2.4251` | `0.0263` / `0.0536` / `0.0083` / `0.0134` | `0.3349` (`3.1%`) | `15.6%` | `0.0363` / `5.2705` / `2.6670` |
| `Qwen3-0.6B` | `182/502` | `0.0168` / `1.0994` / `1.5261` / `1.3860` | `0.0308` / `0.0246` / `0.0123` / `0.0172` | `0.6108` (`0.0%`) | `0.0%` | `0.0079` / `3.3842` / `0.6615` |
| `granite-4.0-h-350m` | `182/502` | `0.0242` / `0.4542` / `2.5449` / `3.6341` | `0.1322` / `0.0590` / `0.0102` / `0.0108` | `0.8907` (`21.9%`) | `15.6%` | `0.0254` / `2.5228` / `1.0962` |
| `granite-4.0-h-1b` | `182/502` | `0.0451` / `2.0939` / `4.7693` / `4.6393` | `0.0671` / `0.1088` / `0.0172` / `0.0304` | `1.0255` (`14.1%`) | `50.0%` | `0.0404` / `8.8145` / `2.7634` |
| `Zamba2-1.2B` | `182/502` | `0.0094` / `0.5844` / `0.8253` / `1.2840` | `0.0165` / `0.0083` / `0.0055` / `0.0068` | `0.6918` (`6.2%`) | `34.4%` | `0.0089` / `7.9543` / `0.3311` |
| `LFM2-1.2B` | `182/502` | `0.0506` / `3.6292` / `1.1626` / `2.9854` | `0.1223` / `0.2311` / `0.3680` / `0.3744` | `1.6926` (`0.0%`) | `0.0%` | `0.0227` / `3.0391` / `1.9866` |

### 3.3 Tables 2A & 2B — Exact `2^G` Magnitude-Weighted Sign-Flip Contrasts (`T_long = 1536 LATE`)

#### Table 2A — Unconditional Pure-KV Lineages (`G_kv = 10`, `13` Models, `2^{10} = 1,024` Flips; INCLUDES `phi4_longrope`)
*Post-downgrade descriptive status:* **No confirmatory family exists.** Descriptive `Holm(3)` on `ΔS` rejects **`0/3`** (`H1 = 0.714844`, `H2 = 0.287109`, `H3 = 0.714844`). All `KL` rows are **exploratory** (`0` post-hoc FWER claimed).

| Contrast | `ΔS` mean (med) | `ΔS` `+/−(/t)` | `ΔS` exact `k_2s/2^G` (`p_2s`) | `KL` mean (med) | `KL` `+/−(/t)` | `KL` exact `k_2s/2^G` (`p_2s`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Q10 - Q00` (`K`-axis \| `V_tok`) | `+0.0912` (`+0.0151`) | `7+/3-` | `366/1024` (`0.357422`) | `+0.6025` (`+0.0358`) | `10+/0-` | `2/1024` (`0.001953`) |
| `Q11 - Q01` (`K`-axis \| `V_ch`) | `+0.1070` (`+0.0255`) | `7+/3-` | `320/1024` (`0.312500`) | `+0.6573` (`+0.0281`) | `9+/1-` | `4/1024` (`0.003906`) |
| `Q01 - Q00` (`V`-axis \| `K_ch`) | `+0.0329` (`+0.0194`) | `7+/3-` | `98/1024` (`0.095703`) | `+0.0069` (`+0.0054`) | `8+/2-` | `34/1024` (`0.033203`) |
| `Q11 - Q10` (`V`-axis \| `K_tok`) | `+0.0487` (`+0.0253`) | `8+/2-` | `122/1024` (`0.119141`) | `+0.0617` (`+0.0077`) | `8+/2-` | `8/1024` (`0.007812`) |
| `k_only4 - v_only4` (bitwise ctrl) | `+0.0086` (`+0.0135`) | `6+/4-` | `760/1024` (`0.742188`) | `+0.0100` (`+0.0076`) | `10+/0-` | `2/1024` (`0.001953`) |
| `Q00_kivi2 - Q00_kivi4` (INT2 step) | `+0.2269` (`+0.1608`) | `6+/4-` | `76/1024` (`0.074219`) | `+0.5535` (`+0.5442`) | `10+/0-` | `2/1024` (`0.001953`) |
| `K` main effect (`0.5×` sum) | `+0.0991` (`+0.0178`) | `7+/3-` | `336/1024` (`0.328125`) | `+0.6299` (`+0.0319`) | `9+/1-` | `4/1024` (`0.003906`) |
| `V` main effect (`0.5×` sum) | `+0.0408` (`+0.0223`) | `8+/2-` | `108/1024` (`0.105469`) | `+0.0343` (`+0.0107`) | `9+/1-` | `4/1024` (`0.003906`) |
| `K×V` interaction (`0.5×DiD`) | `+0.0079` (`+0.0005`) | `5+/5-` | `312/1024` (`0.304688`) | `+0.0274` (`-0.0011`) | `4+/6-` | `290/1024` (`0.283203`) |
| `SnapKV - Q00` (nominal B) | `-0.0493` (`+0.0004`) | `5+/5-` | `402/1024` (`0.392578`) | `+0.4690` (`-0.0083`) | `3+/7-` | `1018/1024` (`0.994141`) |
| `H2O - Q00` (nominal B) | `-0.0274` (`-0.0385`) | `3+/6-/1t` | `132/1024` (`0.128906`) | `+0.0457` (`-0.0078`) | `2+/8-` | `1022/1024` (`0.998047`) |
| `StreamingLLM - Q00` (nominal B) | `-0.0302` (`-0.0399`) | `4+/6-` | `546/1024` (`0.533203`) | `+0.0508` (`+0.0120`) | `8+/2-` | `16/1024` (`0.015625`) |

#### Table 2B — All Attention-Bearing Lineages (`G_kv+hyb = 13`, `17` Models, `2^{13} = 8,192` Flips)

| Contrast | `ΔS` mean (med) | `ΔS` `+/−(/t)` | `ΔS` exact `k_2s/2^G` (`p_2s`) | `KL` mean (med) | `KL` `+/−(/t)` | `KL` exact `k_2s/2^G` (`p_2s`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Q10 - Q00` (`K`-axis \| `V_tok`) | `+0.0573` (`+0.0107`) | `9+/4-` | `3402/8192` (`0.415283`) | `+0.4824` (`+0.0290`) | `12+/1-` | `6/8192` (`0.000732`) |
| `Q11 - Q01` (`K`-axis \| `V_ch`) | `+0.0696` (`+0.0159`) | `8+/5-` | `3124/8192` (`0.381348`) | `+0.5317` (`+0.0281`) | `12+/1-` | `4/8192` (`0.000488`) |
| `Q01 - Q00` (`V`-axis \| `K_ch`) | `+0.0192` (`+0.0164`) | `9+/4-` | `2946/8192` (`0.359619`) | `+0.0059` (`+0.0032`) | `9+/4-` | `1830/8192` (`0.223389`) |
| `Q11 - Q10` (`V`-axis \| `K_tok`) | `+0.0316` (`+0.0137`) | `10+/3-` | `1982/8192` (`0.241943`) | `+0.0553` (`+0.0075`) | `9+/4-` | `172/8192` (`0.020996`) |
| `k_only4 - v_only4` (bitwise ctrl) | `-0.0022` (`+0.0166`) | `8+/5-` | `7588/8192` (`0.926270`) | `+0.0164` (`+0.0085`) | `13+/0-` | `2/8192` (`0.000244`) |
| `Q00_kivi2 - Q00_kivi4` (INT2 step) | `+0.1900` (`+0.1094`) | `8+/5-` | `402/8192` (`0.049072`) | `+0.6645` (`+0.6753`) | `13+/0-` | `2/8192` (`0.000244`) |
| `K` main effect (`0.5×` sum) | `+0.0634` (`+0.0083`) | `8+/5-` | `3242/8192` (`0.395752`) | `+0.5070` (`+0.0285`) | `12+/1-` | `4/8192` (`0.000488`) |
| `V` main effect (`0.5×` sum) | `+0.0254` (`+0.0220`) | `10+/3-` | `2196/8192` (`0.268066`) | `+0.0306` (`+0.0093`) | `10+/3-` | `216/8192` (`0.026367`) |
| `K×V` interaction (`0.5×DiD`) | `+0.0062` (`-0.0002`) | `6+/7-` | `2798/8192` (`0.341553`) | `+0.0247` (`+0.0007`) | `7+/6-` | `824/8192` (`0.100586`) |
| `SnapKV - Q00` (nominal B) | `-0.0786` (`-0.0042`) | `6+/7-` | `1472/8192` (`0.179688`) | `+0.3733` (`-0.0083`) | `4+/9-` | `4090/8192` (`0.499268`) |
| `H2O - Q00` (nominal B) | `-0.0643` (`-0.0232`) | `4+/8-/1t` | `440/8192` (`0.053711`) | `+0.0466` (`-0.0084`) | `3+/10-` | `4094/8192` (`0.499756`) |
| `StreamingLLM - Q00` (nominal B) | `-0.0628` (`-0.0431`) | `5+/8-` | `1944/8192` (`0.237305`) | `+0.0456` (`+0.0105`) | `9+/4-` | `292/8192` (`0.035645`) |

**Heavy-tail & endpoint divergence (`ΔS`, `ΔAcc`, `KL_full`, `log`-ratio):** Contrastive `ΔS` cancels symmetric collapse onto `V_other`; `ΔAcc (Q10 - Q00)` on `G_kv = 10` is non-significant (`mean = -4.19 pp`, `median = -0.78 pp`, `4+/5-/1t`, `k_2s = 432/1024`, `p = 0.4219`). Because `Qwen2.5-1.5B` variants skew the raw `KL` mean (`Q10 - Q00` Student-`t` `CI90 [-0.263, +1.468]` crosses `0`!), we report: (i) `median(Q10 - Q00) / median(Q01 - Q00) = 0.035762 / 0.005373 = 6.66×` (vs outlier-driven mean ratio `87.3×`), and (ii) **variance-stabilized `log(KL_Q10 / KL_Q00)`** on `G_kv = 10`: `mean = 1.684`, `median = 1.259`, `10+/0-`, `k_2s = 2/1024 (p = 0.001953)`. Note also other `V`-axis `KL` contrasts exceed `Q01 - Q00` (`0.0054`): `Q11 - Q10` median is `0.0077` nats, `V` main effect median is `0.0107` nats, and `K×V` interaction (`0.5×DiD`) mean is `+0.0274` nats (`DiD = +0.0548` nats).

### 3.4 Table 3 — Regime Reversal Across Contexts, Sensitivity Strata & `TOST` Equivalence
*`TOST` legend (`LATE` per-model accuracy grid = `1/64 = 1.5625` pp vs `±3.0` pp margin; `EARLY` grid = `1/32 = 3.125` pp > `±3.0` pp):* `EQ‡ (non-robust)` = raw software outputs `EQUIVALENT` for `G_kv+hyb` `T=1536 LATE` only at a knife-edge (`CI90 [-2.96, +0.63] pp, p=0.0493`, `0.04` pp inside `-3.0`) and flips to `INCONC.` on `ex-LFM2` and `merged-Qwen` (and pure-KV `G_kv` ex-`gemma3`† is `INCONC.`, Table 3). `EQ (floor*)` = `EARLY` `16`-twin probe (native `0.0%` on `Qwen3-0.6B and LFM2-1.2B`, `6.2%` on `Llama-3.2-3B`, `9.4%` on `Phi-4`★, `34.4%` on `pythia-2.8b`‡).

| Stratum / Regime | `G` | `KL: Q10 - Q00` (`k/2^G`) | `KL: k_only - v_only` (`k/2^G`) | `KL: SnapKV - Q00` (`k/2^G`) | `KL: H2O - Q00` (`k/2^G`) | `KL: Stream - Q00` (`k/2^G`) | `TOST Q00`: `ΔS` `CI90` (`p`) / `ΔAcc` `CI90` (`p`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `G_kv`, `T=512 LATE` | `10` | `4/1024` (`0.003906`) | `254/1024` (`0.248047`) | `2/1024` (`0.001953`) | `2/1024` (`0.001953`) | `2/1024` (`0.001953`) | `[-0.030, +0.037]` (`p=0.0020`) / `[-0.98, +5.83]` (`p=0.3779`) → `INCONC.` |
| `G_kv+hyb`, `T=512 LATE` | `13` | `4/8192` (`0.000488`) | `434/8192` (`0.052979`) | `2/8192` (`0.000244`) | `2/8192` (`0.000244`) | `2/8192` (`0.000244`) | `[-0.021, +0.033]` (`p=0.0002`) / `[-0.56, +4.65]` (`p=0.2605`) → `INCONC.` |
| `G_kv`, `T=1536 LATE` | `10` | `2/1024` (`0.001953`) | `2/1024` (`0.001953`) | `1018/1024` (`0.994141`) | `1022/1024` (`0.998047`) | `16/1024` (`0.015625`) | `[-0.012, +0.054]` (`p=0.0029`) / `[-3.20, +1.43]` (`p=0.0654`) → `INCONC.` |
| `G_kv+hyb`, `T=1536 LATE` | `13` | `6/8192` (`0.000732`) | `2/8192` (`0.000244`) | `4090/8192` (`0.499268`) | `4094/8192` (`0.499756`) | `292/8192` (`0.035645`) | `[-0.003, +0.050]` (`p=0.0005`) / `[-2.96, +0.63]` (`p=0.0493`) → `EQ‡ (non-robust)` |
| `G_kv` ex-`gemma3`†, `1536 LATE` | `9` | `2/512` (`0.003906`) | `2/512` (`0.003906`) | `8/512` (`0.015625`) | `4/512` (`0.007812`) | `16/512` (`0.031250`) | `[-0.007, +0.062]` (`p=0.0059`) / `[-3.60, +1.64]` (`p=0.0977`) → `INCONC.` |
| `G_kv+hyb` ex-`LFM2`, `1536 LATE` | `12` | `2/4096` (`0.000488`) | `2/4096` (`0.000488`) | `4090/4096` (`0.998535`) | `4094/4096` (`0.999512`) | `292/4096` (`0.071289`) | `[-0.009, +0.045]` (`p=0.0007`) / `[-3.22, +0.70]` (`p=0.0740`) → `INCONC.` |
| `G_kv` merged-Qwen (`qwen25+3`), `1536 LATE` | `9` | `2/512` (`0.003906`) | `2/512` (`0.003906`) | `506/512` (`0.988281`) | `510/512` (`0.996094`) | `16/512` (`0.031250`) | `[-0.016, +0.052]` (`p=0.0039`) / `[-3.34, +1.75]` (`p=0.0781`) → `INCONC.` |
| `G_kv+hyb` merged-Qwen (`qwen25+3`), `1536 LATE` | `12` | `6/4096` (`0.001465`) | `2/4096` (`0.000488`) | `2042/4096` (`0.498535`) | `2046/4096` (`0.499512`) | `202/4096` (`0.049316`) | `[-0.005, +0.048]` (`p=0.0007`) / `[-3.03, +0.79]` (`p=0.0574`) → `INCONC.` |
| `G_kv`, `T=1536 EARLY` (`16`-tw.) | `10` | `N/A` | `N/A` | `2/1024` (`0.001953`) | `N/A (not run)` | `2/1024` (`0.001953`) | `[-0.043, +0.011]` (`p=0.0010`) / `[-2.50, +1.25]` (`p=0.0391`) → `EQ (floor*)` |
| `G_kv+hyb`, `T=1536 EARLY` (`16`-tw.) | `13` | `N/A` | `N/A` | `2/8192` (`0.000244`) | `N/A (not run)` | `2/8192` (`0.000244`) | `[-0.029, +0.017]` (`p=0.0001`) / `[-2.38, +1.89]` (`p=0.0244`) → `EQ (floor*)` |

**Two central exploratory takeaways (with exact boundary conditions):**
1. **`K`-axis `KL` sensitivity holds across all 6 lineage definitions *at `T = 1536 LATE`*, NOT bitwise at `T = 512 LATE`:** At `T = 1536 LATE`, `Q10 - Q00` and `k_only4 - v_only4` satisfy `p_2s ∈ [0.000244, 0.003906]` across all 6 definitions (while raw `G_kv` `Q10-Q00` `CI90` crosses `0`, as disclosed above). **At `T = 512 LATE`, bitwise `k_only4 - v_only4` is non-significant** (`G_kv`: `254/1024, p = 0.248047`; `G_kv+hyb`: `434/8192, p = 0.052979`).
2. **Matched-byte eviction reverses sign across context regimes (context length, fact distance, and `SWA` confound noted):**
   - At **`T = 512 LATE`**, `KIVI-INT4` beats `SnapKV`, `H2O`, and `StreamingLLM` on `10/10` `G_kv` lineages by sign-flip (`k_2s = 2/1024` reflects `10/10` same-sign extremeness, **not** a precise location test — note `StreamingLLM` `CI90 [-0.05, +4.11]` crosses `0` due to `gemma-3`† `12.05` nats skew).
   - At **`T = 1536 EARLY` (`16` twins; `H2O` not run)**, `KIVI-INT4` beats `StreamingLLM` and `SnapKV` on `10/10` `G_kv` (`2/1024`) and `13/13` `G_kv+hyb` (`2/8192`).
   - At **`T = 1536 LATE`**, `G_kv = 10` is dominated by gate-failing `gemma-3-1b-pt`† (`gate = 0/64 & 4/64`, `native = 1.6%`, `SnapKV KL = 4.7881`). Excluding `gemma-3`† (`G = 9`), `H2O` has lower `KL` than `Q00` on `8/9` (`4/512, p = 0.007812`, `Falcon3` `+0.001760` loses), and `SnapKV` yields **`7` wins / `2` losses** (`Falcon3`: `SnapKV = 0.005930902` vs `Q00 = 0.005930588`, diff `+3.136e-07`; `Phi-4`: `+0.002190`; `k_2s = 8/512, p = 0.015625`).

### 3.5 Table 4 — Spotlight on Sole Dual-Gate Competent Model (`microsoft/Phi-4-mini-instruct`★, `gate = 50/64, 46/64`)
Only `LATE` tiers exceed the `70%` competence threshold (`EARLY` native drops to `9.4%`).

| Tier | Nat `Acc` | `Q00` | `Q10` | `Q01` | `k_only / v_only` | `Q00_kivi2` | `Streaming` | `H2O` | `SnapKV` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `T=512 LATE` (`32` twins = `64` q; `182/512` kept) | `76.6%` | `75.0%` (`0.0104`) | `71.9%` (`0.0223`) | `75.0%` (`0.0207`) | `73.4%` (`0.0153`) / `76.6%` (`0.0022`) | `70.3%` (`0.2628`) | `65.6%` (`0.1957`) | `0.0%` (`5.0009`) | `10.9%` (`4.4602`) |
| `T=1536 LATE` (`32` twins = `64` q; `502/1536` kept) | `73.4%` | `71.9%` (`0.0188`) | `76.6%` (`0.0613`) | `71.9%` (`0.0388`) | `73.4%` (`0.0139`) / `73.4%` (`0.0065`) | `42.2%` (`0.8999`) | `73.4%` (`0.0107`) | `75.0%` (`0.0142`) | `81.2%` (`0.0210`) |
| `T=1536 EARLY` (`16` twins = `32` q, expl.; `502/1536`) | `9.4%` | `12.5%` (`0.0090`) | `N/A` | `N/A` | `N/A` / `N/A` | `N/A` | `0.0%` (`8.2503`) | `N/A` | `6.2%` (`1.9365`) |

At `T=512 LATE`, `H2O` collapses `Phi-4`★ from `76.6%` to `0.0%` (`KL = 5.000936`) and `SnapKV` to `10.9%` (`KL = 4.460152`), while `KIVI-INT4` retains `75.0%` (`KL = 0.010374` — `482.1×` unrounded KL ratio vs `H2O`). At `T=1536 LATE`, `H2O` (`75.0%, KL = 0.0142`) and `SnapKV` (`81.2%, KL = 0.0210`) are comparable to `KIVI-INT4` (`71.9%, KL = 0.0188`), while `KIVI-INT2` falls to `42.2%` (`KL = 0.8999`).

### 3.6 Table 5 — Ordinary Lineage `LOFO-CV` (`λ = 1.0` Fixed; Baseline-Relative `Q²_OOF`)
*Sanity baseline note:* `B0` predicts the fold training mean `ȳ_{-i}`, so under baseline-relative normalization `Q²_OOF(B0) ≡ 0.0000` and `Spearman ρ(B0) ≡ -1.000*` by construction.

| Stratum & Target | `B0` Mean (`Q² / MAE / ρ`) | `B1` `native_S` (`Q² / MAE / ρ`) | `B2` `logP+GQA` (`Q² / MAE / ρ`) | `B3` `QDQ_err` (`Q² / MAE / ρ`) |
| :--- | :---: | :---: | :---: | :---: |
| `G_kv=10`, `ΔS_Q00` | `+0.0000` / `0.0517` (`-1.000`*) | `+0.4542` / `0.0363` (`+0.345`) | `-0.6319` / `0.0645` (`-0.685`) | `-0.0733` / `0.0543` (`+0.285`) |
| `G_kv=10`, `KL_Q00` | `+0.0000` / `0.0237` (`-1.000`*) | `-0.1169` / `0.0280` (`-0.600`) | `-0.4790` / `0.0351` (`-0.612`) | `+0.2611` / `0.0223` (`+0.551`) |
| `G_kv=10`, `KL_Q10` | `+0.0000` / `0.9739` (`-1.000`*) | `-0.1781` / `1.1448` (`-0.661`) | `-0.3977` / `1.2701` (`-0.297`) | `-0.8739` / `1.3499` (`-0.309`) |
| `G_kv+hyb=13`, `ΔS_Q00` | `+0.0000` / `0.0479` (`-1.000`*) | `-0.1408` / `0.0476` (`-0.121`) | `-0.4779` / `0.0581` (`-0.934`) | `-0.1355` / `0.0533` (`-0.269`) |
| `G_kv+hyb=13`, `KL_Q00` | `+0.0000` / `0.0384` (`-1.000`*) | `-0.0759` / `0.0411` (`-0.198`) | `-0.2943` / `0.0434` (`-0.319`) | `-0.0539` / `0.0347` (`-0.011`) |

**Mixed / negative finding:** Coarse architecture scalars (`B2: logP+GQA`) fail to improve baseline-relative squared error on any target (`Q²_OOF = -0.2943` to `-0.6319`). On `G_kv = 10`, `B1 (native_S)` yields `+0.4542` on `ΔS_Q00` and `B3 (QDQ_err)` yields `+0.2611` on `KL_Q00`; across `G_kv+hyb = 13`, none of `B1–B3` improves baseline-relative squared error (`-0.0539` to `-0.4779`).

### 3.7 Pure-`O(1)` Controls (`G_0kv = 2`)
Both `AntonV/mamba2-1.3b-hf` (`rev=703e19a43f`, `0/48` KV layers, `385` fwd calls) and `BlinkDL/rwkv7-world-1.5B` (`rev=2c0ebae3b3`, `0/24` KV layers, `384` fwd calls) passed exact `max_noop_diff = 0.0`, bitwise axis checks, and `0.00e+00` chain-rule error.

---

## 4. Threats to Validity & Class III Limitations

1. **Competence Gate Downgrade (`1/19`):** Sub-4B models largely fell below `45/64` (`Phi-4` `50/46`; next closest: `Qwen2.5-1.5B-Instruct 35/39`, `Llama-3.2-3B 39/32`, `Falcon3-3B-Base 36/29`). Scaling to `7B–14B` models is needed for `|G_comp| >= 7`.
2. **Post-Downgrade Exploratory Status & Convenience Cohort:** No confirmatory family exists; lineages form a convenience cohort of 15 open-weight families, not randomly sampled independent architectures.
3. **Confounded `FP32` / `SWA` Outlier & `pythia` `g_v = 80`:** `gemma-3-1b-pt`† is simultaneously the only `FP32` model, the only `FP32`-metadata ledger, and the only `SWA = 512` model (with nominal vs physical sliding-layer cost differing by `1.82×`). `pythia-2.8b`‡ (`D = 80`) uses per-head `g_v = 80` rather than `g = 32` and carries `8,192` B/layer (`0.17%`) rounding slack.
4. **Pilot-Informed Filler (Amendment 3) & `DynamicCache` Bugfix (Amendment 4):** Amendment 3 lifted `Qwen2.5-1.5B-Instruct` (`5/64 → 39/64`, selection-on-outcome risk for `qwen25`). Standalone CPU audit (`228`) preceded Amendment 3; live GPU runs (`229`/`229b`/`229c`) re-verified `ΔL == 0` and flush invariants afterward. Amendment 4 modified evicted-arm cache rebuilding after prespec SHA `5c8446c6…`.
5. **Single Prompt Family, `EARLY` Scope, & `fake-QDQ`:** One selector-conditioned task, one seed, `16`-twin `EARLY` without `H2O`, and analytical `fake-QDQ` rather than fused CUDA/Triton kernels. `transformers 5.24` emitted benign `past_key_values → cache` warnings on `pythia-2.8b`‡ and `Phi-4-mini-instruct`★.

---

## 5. Tentative Practitioner Guidance (Subject to `>= 7B` Confirmation)

Based strictly on **exploratory** `KL_full` evidence across these sub-4B models (pending confirmatory testing at `>= 7B` scale):
- **Prioritize per-channel Key quantization in `KIVI-INT4`:** Switching Keys to per-token raised `KL_full` on `10/10` `G_kv` lineages at `T = 1536 LATE` (median `3.52×` lineage-averaged; `277.26×` peak on `Qwen2.5-1.5B`; `log`-ratio `2/1024`; `ΔAcc` non-significant), whereas Value-axis median `KL` changes ranged from `0.0054` (`Q01-Q00`) to `0.0077` (`Q11-Q10`) and `0.0107` (`V` main effect). At `T = 512 LATE`, bitwise `k_only4 - v_only4` was non-significant (`p = 0.2480` on `G_kv`).
- **Match eviction vs. quantization to absolute token budget, fact distance, and `SWA`:** Under lower absolute kept-token counts (`T = 512 LATE`, `182` tok) or distant facts (`T = 1536 EARLY`), `KIVI-INT4` achieved lower `KL_full` than `SnapKV`/`StreamingLLM` (and `H2O` at `T = 512 LATE`). On non-`SWA` pure-KV lineages at `T = 1536 LATE` (`502` kept tok, facts inside window), `8/9` (`H2O`) and `7/9` (`SnapKV`) achieved lower `KL_full` than `KIVI-INT4`; apply eviction cautiously on `SWA` models (`gemma-3-1b-pt`† reached `4.79` nats even with `1.82×` model-wide / `2.14×` sliding-layer analytical byte headroom).
- **Prefer live cache tomography over coarse scalar heuristics:** `log(params)` + `GQA` failed to improve baseline-relative `LOFO` squared error; run `omri --kv-competent-mri` before deploying compressed KV caches.

---

## 6. Reproducibility & References

- **CLI:** `pip install "omri[scan]==1.1.8"` → `omri --model <hf_id> --dtype bfloat16 --kv-competent-mri --out mri.json`
- **Tests & Notebook:** `python -B -m unittest -v tests/test_omri_suite.py` (`21/21 OK`) · `notebooks/OMRI_v1_1_8_1Click_Suite_Replication.ipynb`
- **Primary References:**
  1. Liu, Z., Yuan, J., Jin, H., et al. (2024). *KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache.* ICML 2024.
  2. Zhang, Z., Sheng, Y., Zhou, T., et al. (2023). *H2O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models.* NeurIPS 2023.
  3. Li, Y., Huang, Y., Yang, B., et al. (2024). *SnapKV: LLM Knows What You are Looking for Before Generation.* NeurIPS 2024.
  4. Xiao, G., Tian, Y., Chen, B., et al. (2024). *Efficient Streaming Language Models with Attention Sinks.* ICLR 2024.
  5. Holm, S. (1979). *A simple sequentially rejective multiple test procedure.* Scand. J. Stat., 6(2), 65–70.
  6. Schuirmann, D. J. (1987). *A comparison of the two one-sided tests procedure...* J. Pharmacokinet. Biopharm., 15(6), 657–680.
  7. Kullback, S., & Leibler, R. A. (1951). *On Information and Sufficiency.* Ann. Math. Stat., 22(1), 79–86.
  8. Mantush, M. (2026). *OMRI Preprints #1–#12* (incl. Preprint #12 `OMRI-KVCACHE-FRACTURE`, [`10.5281/zenodo.25478027`](https://doi.org/10.5281/zenodo.25478027); Concept DOI [`10.5281/zenodo.25320884`](https://doi.org/10.5281/zenodo.25320884)).

---

## Appendix A — Table 6 (Crosswalk): Full `19 → 15` Lineage Crosswalk, Revisions, Precision, Per-Layer Byte Budgets & Invariant Ledger

*Reconciliation:* `17 × 1,808` (`30,736`) + `rwkv7-world-1.5B=384 + mamba2-1.3b-hf=385` = **`31,505`** fwd calls (`max VRAM = 11.835 GiB < 13.5 GiB`). `Dtype:` **`16` `bfloat16`** (`12` KV + `4` HYB) + **`1` `float32`** (`gemma-3`†) + **`2` `float16`** (`G_0kv`) = `19`. `bpt`: per-layer `2·H_kv·D·b_native`. `Slack (S/L)`: per-layer `kivi_bytes - keep·bpt` (`0/0` on `16/17`; `0/8,192` B/layer on `pythia-2.8b`‡, `262,144` B across `32` layers).

| Model ID | Lineage | Rev. (`10`-hex) | Dtype | KV/L | Fwd | VRAM (GiB) | `bpt` | Keep (`S/L`) | Slack (`S/L` B) | Max `chain_err` | Bitwise | No-Op |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `unsloth/gemma-3-1b-pt` | `gemma3_swa` | `34a98bf3ea` | `float32` | `26/26` | `1808` | `6.696` | `2048` | `122/314` | `0/0` | `8.88e-15` | `1/1` | — |
| `ibm-granite/granite-4.0-h-350m` | `granite4_hybrid` | `3b17b717b8` | `bfloat16` | `4/32` | `1808` | `1.741` | `1024` | `182/502` | `0/0` | `2.66e-15` | `1/1` | — |
| `ibm-granite/granite-4.0-h-1b` | `granite4_hybrid` | `d18cca4c12` | `bfloat16` | `4/40` | `1808` | `4.072` | `2048` | `182/502` | `0/0` | `5.33e-15` | `1/1` | — |
| `Zyphra/Zamba2-1.2B` | `zamba2_hybrid` | `6b05bf29d1` | `bfloat16` | `6/38` | `1808` | `5.561` | `16384` | `182/502` | `0/0` | `1.78e-15` | `1/1` | — |
| `LiquidAI/LFM2-1.2B` | `lfm2_hybrid` | `40f3da0d01` | `bfloat16` | `6/16` | `1808` | `4.074` | `2048` | `182/502` | `0/0` | `3.55e-15` | `1/1` | — |
| `unsloth/Llama-3.2-3B` | `llama32` | `d4446454d8` | `bfloat16` | `28/28` | `1808` | `10.984` | `4096` | `182/502` | `0/0` | `3.55e-15` | `1/1` | — |
| `BlinkDL/rwkv7-world-1.5B` | `rwkv7_dplr` | `2c0ebae3b3` | `float16` | `0/24` | `384` | `10.398` | `N/A` | `N/A` | `N/A (0-KV)` | `0.00e+00` | `1/1` | `0.0` |
| `Qwen/Qwen2.5-3B` | `qwen25` | `3aab1f1954` | `bfloat16` | `36/36` | `1808` | `9.453` | `1024` | `182/502` | `0/0` | `2.66e-15` | `1/1` | — |
| `tiiuae/Falcon3-3B-Base` | `falcon3` | `092c29e311` | `bfloat16` | `22/22` | `1808` | `8.818` | `4096` | `182/502` | `0/0` | `2.66e-15` | `1/1` | — |
| `EleutherAI/pythia-2.8b` | `pythia` | `2a259cdd96` | `bfloat16` | `32/32` | `1808` | `11.514` | `10240` | `173/473` | `0/8192` | `4.44e-15` | `1/1` | — |
| `microsoft/Phi-4-mini-instruct` | `phi4_longrope` | `cfbefacb99` | `bfloat16` | `32/32` | `1808` | `11.835` | `4096` | `182/502` | `0/0` | `7.11e-15` | `1/1` | — |
| `Qwen/Qwen2.5-1.5B` | `qwen25` | `8faed761d4` | `bfloat16` | `28/28` | `1808` | `5.284` | `1024` | `182/502` | `0/0` | `3.55e-15` | `1/1` | — |
| `Qwen/Qwen2.5-1.5B-Instruct` | `qwen25` | `989aa7980e` | `bfloat16` | `28/28` | `1808` | `5.284` | `1024` | `182/502` | `0/0` | `7.11e-15` | `1/1` | — |
| `HuggingFaceTB/SmolLM2-1.7B` | `smollm2` | `effd688a12` | `bfloat16` | `24/24` | `1808` | `9.482` | `8192` | `182/502` | `0/0` | `7.11e-15` | `1/1` | — |
| `stabilityai/stablelm-2-1_6b` | `stablelm2` | `f499ead74c` | `bfloat16` | `24/24` | `1808` | `9.504` | `8192` | `182/502` | `0/0` | `2.66e-15` | `1/1` | — |
| `allenai/OLMo-2-0425-1B` | `olmo2` | `a1847dff35` | `bfloat16` | `16/16` | `1808` | `6.001` | `8192` | `182/502` | `0/0` | `2.66e-15` | `1/1` | — |
| `Qwen/Qwen3-0.6B-Base` | `qwen3` | `da87bfb608` | `bfloat16` | `28/28` | `1808` | `5.138` | `4096` | `182/502` | `0/0` | `5.33e-15` | `1/1` | — |
| `Qwen/Qwen3-0.6B` | `qwen3` | `c1899de289` | `bfloat16` | `28/28` | `1808` | `5.138` | `4096` | `182/502` | `0/0` | `2.66e-15` | `1/1` | — |
| `AntonV/mamba2-1.3b-hf` | `mamba2_ssm` | `703e19a43f` | `float16` | `0/48` | `385` | `4.000` | `N/A` | `N/A` | `N/A (0-KV)` | `0.00e+00` | `1/1` | `0.0` |

---

## Appendix B — Eight Displayed Per-Lineage `KL` Contrast Vectors (`d_i`, `G_kv+hyb = 13`, `6`-d.p. Rounded)

The `8` lineage-averaged `KL` vectors below (rounded to `6` d.p.; `falcon3` `1536 Snap-Q00` printed in scientific notation to expose its exact `+3.136e-7` sign) support independent checking of the **displayed `KL` contrasts** in Tables 2A, 2B, and 3 (`10` `KV` rows form `G_kv = 10`). **Full-precision machine-readable vectors for all remaining contrasts (`ΔS`, `Q11`, `INT2`, `T=512` `Q10`/`H2O`/`SnapKV`/`Streaming`, `EARLY` `Streaming`, and `TOST` endpoint vectors)** are archived in `benchmarks/results/omri_paper13_kv_competent_empirical.json` and `benchmarks/results/omri_paper13_sensitivity_and_stats.json`. Identical deletion numerators (`4090`, `4094`, `292`, `16`) occur when deleting a moderate positive entry leaves the same count of extreme flips above `|∑d_i|` in the reduced `2^{G-1}` enumeration.

| Lineage | Str. (`n`) | `1536 Q10-Q00` | `1536 Q01-Q00` | `1536 ko-vo` | `1536 Snap-Q00` | `1536 H2O-Q00` | `1536 Str-Q00` | `512 ko-vo` | `EARLY Snap-Q00` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `falcon3` | `KV` (`1`) | `+0.014104` | `+0.003240` | `+0.002672` | `+3.136e-07` | `+0.001760` | `+0.010199` | `+0.001929` | `+0.339831` |
| `gemma3_swa` | `KV` (`1`) | `+0.028976` | `-0.000737` | `+0.005803` | `+4.777287` | `+0.533770` | `+0.018566` | `+0.008512` | `+3.146059` |
| `granite4_hybrid` | `HYB` (`2`) | `+0.232388` | `+0.040393` | `+0.089488` | `-0.079068` | `-0.085954` | `-0.015738` | `+0.021246` | `+1.896908` |
| `lfm2_hybrid` | `HYB` (`1`) | `-0.003301` | `-0.030171` | `+0.014242` | `+0.252103` | `+0.245643` | `+0.108750` | `+0.072411` | `+1.963909` |
| `llama32` | `KV` (`1`) | `+0.016477` | `+0.007507` | `+0.008511` | `-0.008163` | `-0.007290` | `+0.013456` | `+0.003891` | `+1.821482` |
| `olmo2` | `KV` (`1`) | `+0.002578` | `+0.016175` | `+0.007824` | `-0.008342` | `-0.009328` | `+0.149553` | `+0.010980` | `+0.249257` |
| `phi4_longrope` | `KV` (`1`) | `+0.042548` | `+0.020052` | `+0.007461` | `+0.002190` | `-0.004613` | `-0.008070` | `+0.013053` | `+1.927421` |
| `pythia` | `KV` (`1`) | `+0.672804` | `-0.005130` | `+0.019188` | `-0.028595` | `-0.012824` | `+0.155731` | `-0.028973` | `+0.434667` |
| `qwen25` | `KV` (`3`) | `+4.808173` | `+0.001903` | `+0.021917` | `-0.014936` | `-0.008351` | `+0.159840` | `+0.010524` | `+2.811575` |
| `qwen3` | `KV` (`2`) | `+0.324981` | `+0.000061` | `+0.004783` | `-0.013253` | `-0.018239` | `+0.010507` | `+0.008352` | `+1.642134` |
| `smollm2` | `KV` (`1`) | `+0.024769` | `+0.011121` | `+0.006327` | `-0.007082` | `-0.006880` | `-0.002295` | `+0.017334` | `+5.723814` |
| `stablelm2` | `KV` (`1`) | `+0.089452` | `+0.014803` | `+0.015313` | `-0.009194` | `-0.010607` | `+0.000742` | `+0.004905` | `+2.418581` |
| `zamba2_hybrid` | `HYB` (`1`) | `+0.016701` | `-0.002444` | `+0.009096` | `-0.009704` | `-0.010963` | `-0.008182` | `+0.004770` | `+0.322155` |

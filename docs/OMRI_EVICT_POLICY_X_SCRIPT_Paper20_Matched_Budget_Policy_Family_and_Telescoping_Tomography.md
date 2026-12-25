# OMRI Preprint #20 (`OMRI-EVICT-POLICY-X-SCRIPT`): Matched-Budget (`K=502`) Eviction Policy Family × Script-Switch Salience Crossover and Window-vs-Pooling Telescoping Tomography on `Tesla T4 (sm_75)`

**Author:** Mike Mantush (ORCID: [`0009-0004-8539-6661`](https://orcid.org/0009-0004-8539-6661)), Arkon Research  
**Software Suite:** `OMRI (Open LLM MRI) v1.2.6` (`56` Python modules, `23` instrument modules, `22` binary CI gates, `Apache-2.0`; dataset/manuscript `CC-BY-4.0`)  
**Concept DOI (latest):** [`10.5281/zenodo.25320884`](https://doi.org/10.5281/zenodo.25320884) *(previous `v1.2.5` software: [`10.5281/zenodo.25618440`](https://doi.org/10.5281/zenodo.25618440), Preprint #19: [`10.5281/zenodo.25618457`](https://doi.org/10.5281/zenodo.25618457), Preprint #18 `v2`: [`10.5281/zenodo.25613791`](https://doi.org/10.5281/zenodo.25613791), Preprint #17: [`10.5281/zenodo.25584636`](https://doi.org/10.5281/zenodo.25584636), Preprint #16: [`10.5281/zenodo.25575563`](https://doi.org/10.5281/zenodo.25575563))*  
**Motto:** *`Science ≈ Result(Criticism) | Honesty, Reproducibility, Openness`*

> **Publication Status, Local Pre-Registration & Scope Disclosure:** This document is a **self-deposited scientific preprint** archived on CERN Zenodo and has **not** undergone external academic journal or conference peer review. Multi-model LLM audit logs record arithmetic and consistency checks only and are not academic peer review, evidence of external scientific validity, or timestamp authentication. Protocol `OMRI_PAPER20_EVICT_POLICY_X_SCRIPT_V126` (`prespec SHA-256: dac2b223f5acc42fd2ff763995c2994e075fa8f37452de72fa5ff2a19e3f2048`) was locked **locally** before any target-model GPU forward pass (reusing Preprint `#19`'s outcome-blind tokenizer census `SHA-256: e56d9c8c437a3b06...`); it is **not** registered on OSF. All **`20` models** (`16` distinct primary full-KV lineages + `4` controls) executed on homogeneous single-provider headless Google Colab **`Tesla T4 (sm_75)`** containers (`torch 2.14.1+cu130`, `CUDA 13.0`, NVIDIA driver `580.82.07`, `triton 3.8.0`, pinned `transformers 5.20.2`, **`1` shared `706`-package `pip_freeze_sha256` snapshot archived verbatim in `omri_paper20_evict_policy_empirical.json`**, **`0` transformer layers and `0` bytes offloaded to CPU**, **`19/19` attention models profiled in situ**). **Estimand Scope:** The signed `2×2` crossover operator $D_Y$ estimates a **bidirectional script-switch crossover contrast** (canceling additive context difficulty and static token-identity priors), not pure visual glyph causality independent of higher-order `context × subword-familiarity` interactions.

---

## Abstract

Preprint `#19` (`OMRI-SCRIPT-SALIENT-2X2`) established that single-token script-switched values survive prefix-global **`H2O_502`** eviction more often than in-script values in `EN × RU`, yet two questions remained open: (1) is this script-switch retention asymmetry specific to cumulative prefix-global `H2O`, or does it persist under query-aware observation-window (`SnapKV`, `W=32, k=5`), single-step (`TOVA`), and attention-free geometric (`KeyL2`: Devoto et al., EMNLP 2024, `arXiv:2406.11430` show that **low** key $L_2$ norm correlates with **high** attention and therefore prescribe **keeping keys with the lowest `||k||_2`**) eviction rules at the exact same cache budget? And (2) when the target value token is 100% protected inside `R=249` (`inside_rec`, `D_retain ≡ 0`, non-zero background `D_KL` arising solely from non-target middle-cache eviction), does `SnapKV_w32` systematically alter `inside_rec` `D_KL` relative to `H2O`?

Here we introduce **`omri.instruments.evict_policy_x_script_mri`** (`OMRI v1.2.6`, `56` Python modules, `23` instruments, `22` binary CI gates) and evaluate **`20` open-weight models** (`16` primary + `4` controls) across **`11` cache policies (`7` live-decoded + `4` zero-decode retention sweeps)**: a **strict uniform protected budget** across **`6` live-decoded scored policies** (`h2o_502`, `h2o_w32_502`, `snapkv_w32_502`, `tova_502`, `keyl2_min_502` [Devoto et al. low-norm retention], and `keyl2_max_502` [opposite-direction high-norm negative control]; all sharing `K = 502` = `S = 4` sinks + `R = 249` recent + `A = 249` scored from identical `U = [4, 1287)`, uncompacted RoPE `position_ids`, uniform per-layer shared KV indices, deterministic index-ascending ties), plus **`1` live-decoded zero-score recency floor** (`streaming_502`, `S = 4 + last 498`, `A = 0`, `D_retain ≡ 0.0` by construction) and **`4` zero-decode retention-only window sweeps** (`h2o_w8_502`, `snapkv_w8_502`, `h2o_w64_502`, `snapkv_w64_502`, sharing the same `S=4, R=249, A=249` budget). First, in a prerequisite **per-policy `4`-policy Hook-vs-Native `eager` audit** (`8` balanced `T=1536` prompts × **`18` audited KV models** = **`17` finite-`FP16`-`eager` models + `1` `nemotron4_4b` `FP16`-`eager` overflow**, excluding zero-KV `mamba2_0kv` and `FP16`-non-finite control `gemma3_4b_swa`; exact `5`-way disjoint partition **`5 + 0 + 9 + 3 + 1 = 18`**, where the `0` term denotes `0/3` `hook` certifications against `eager_h1`):
- **`5/17`** finite-`eager` models (`['bloomz_3b', 'falcon3_3b', 'olmo2_1b', 'phi4_mini', 'starcoder2_3b_swa']`; `nemotron4_4b` is **excluded** from `17` and does **not** count toward `5`) passed `mean Jaccard >= 0.99 & mean KL <= 1e-3` across **all 4** attention-scored policies against unmodified HuggingFace `eager`.
- **`9` models** (`['danube3_4b', 'gemma1_2b', 'granite33_2b', 'llama32_3b', 'qwen3_4b', 'sarashina22_3b', 'smollm3_3b', 'stablelm3_3b', 'gemma2_2b_swa']`) auto-switched prefill scoring directly to **unmodified HuggingFace `eager`** (`obs72 = 0.00e+00`), and **`3` `6B–7B` models** (`['deepseek_7b', 'mistral_7b', 'yi15_6b']`) auto-switched to per-head in-place `FP16` `eager_h1` (`Layer-0 l0 = 0.0`; `72`-token full-depth probe `max |Δs| = 8.40e-02` across the `3` selected models [`deepseek_7b=2.42e-02 (30L), mistral_7b=3.36e-02 (32L), yi15_6b=8.40e-02 (32L)`], vs `1.20e-01` across all `17` probed models on `qwen3_4b`, which ran unmodified `eager`; full `T=1536` `D`-level `eager_h1`-vs-unmodified-`eager` deviation is unmeasured due to `15 GiB` T4 `output_attentions=True` VRAM limits).
- **`nemotron4_4b`** (`14,048,808,960` non-finite `FP16 eager` entries at `T=1536`) remained on `FP32` `hook`; in its in-shard causal-masked `FP32`-attention `eager` audit (`raw_nf = 0`), **`3/4` policies passed** (`h2o_502`, `snapkv_w32_502`, `tova_502`), whereas **`h2o_w32_502` failed `KL <= 1e-3`** (`mean Jaccard = 0.99866`, `mean KL = 4.47e-03`, `max KL = 3.43e-02`, `all_4_policies_certified = False`, entering `nemotron4_4b`'s `h2o_w32_502` telescoping step; across the `3` `hook`-scored primary gated lineages [`bloomz_3b, phi4_mini, nemotron4_4b`], `8`-prompt audit-sample max `|ΔD_ret| = 1.67 pp` [`bloomz_3b`] and max `|ΔD_KL| = 3.76e-02` nats across all `4` policies [`nemotron4_4b` `h2o_w32_502`], or `1.07e-02` nats on `h2o_502/snapkv_w32_502` [`bloomz_3b`; `nemotron4_4b` `7.31e-03`]).

Second, on the primary **`EN × RU` (`Latin × Cyrillic`) `4`-cell competence-gated (`>=24/32`) two-sided exact paired sign-flip `Holm(3)` family** (`G = 11` nominal mixed-scorer panel [`2` all-4-certified `hook` + `5` unmodified `eager` + `3` `eager_h1` + `1` `nemotron4_4b`], `G_shape = 9`, tier `CONFIRMATORY_GE8`, **`2/3` rejections** at `α = 0.05`):
- **`H1` (`D_ret(snapkv_w32) - D_ret(h2o)`, `mid_evict`, `G=11`):** mean **`-0.207498`** (`-20.75 pp`, median `-0.201389`, `0/11/0` pos/neg/tie), **`p_Holm(3) = 0.002930`** (**REJECT H0**; descriptive `10k BCa 95% CI [-0.23483, -0.18178]`). An exact ordered algebraic path decomposition (`max |err| = 2.22e-16`) partitions this `-20.75 pp` attenuation (from `D_ret(h2o) = +22.45 pp` on `G=11` [`+19.69 pp` across all `16` finite primaries] to `D_ret(snapkv_w32) = +1.70 pp`) into window restriction `D_ret(h2o_w32 - h2o) = -5.33 pp` (`p_perm = 9.77e-04`) plus subsequent 1D `k=5` pooling `D_ret(snapkv_w32 - h2o_w32) = -15.42 pp` (`p_perm = 9.77e-04`).
- **`H2` (`D_ret(keyl2_min) - D_ret(h2o)`, `mid_evict`, `G=11`):** mean **`-0.140713`** (`-14.07 pp`, median `-0.148611`, `0/11/0` pos/neg/tie), **`p_Holm(3) = 0.002930`** (**REJECT H0**; descriptive `10k BCa 95% CI [-0.15933, -0.11811]`). Importantly, `keyl2_min_502` itself exhibits a **positive** script-switch retention crossover **`D_ret(keyl2_min) = +8.38 pp`** (`p_perm = 9.77e-04`, consistent with script-switched keys having lower $L_2$ norm `D_key_l2_val_z = -0.2175` and Devoto et al.'s low-norm retention rule, whereas opposite-direction `keyl2_max_502` collapses to `-0.12 pp`); `H2 = +8.38 - (+22.45) = -14.07 pp` is negative because attention-free `keyl2_min_502` captures only `37.3%` of query-cumulative `H2O_502`'s script-switch retention boost. Both `H1` and `H2` remain `100%` negative and significant under `drop_eager_h1_audited_3_models` (`G=8`, `H1=-19.88 pp`, `H2=-12.81 pp`, both `p_Holm=0.0234`), `drop_nemotron4_4b` (`G=10`, both `p_Holm=0.0059`), and `collapse_identical_shapes` (`G_shape=9`, both `p_Holm=0.0117`), and remain `7/7` negative when dropping both `nemotron4_4b` and `eager_h1` (`G=7`: `H1=-20.98 pp`, `H2=-13.37 pp`, `p_Holm=0.0469`, downgraded to `DESCRIPTIVE` with `reject_holm3=False` solely due to the prespecified `G >= 8` sample-size floor, not a null effect).
- **`H3` (`D_KL(snapkv_w32) - D_KL(h2o)`, window-disjoint `inside_rec`, `96` queries/model [`4×` `#19` within-model query count], `64 < d_rec < 249`, `D_retain ≡ 0`, `G=11` lineages):** mean **`+0.281951`** nats, **median `+0.078567`** nats (`8/3/0` pos/neg/tie), **`p_Holm(3) = 0.190430`** (**FAIL TO REJECT H0**). Do **not** over-interpret the descriptive-only `10k BCa 95% CI [+0.01646, +0.97381]`: `n=11` `BCa` on the mean is distorted by a single extreme `eager_h1`-scored outlier (`deepseek_7b = +2.3304` nats), `3/11` `H3` values rely on `eager_h1` (`T=1536` `D_KL` drift unmeasured), and `H3` is **inconclusive and LOLO-fragile in both directions** (dropping `deepseek_7b` reduces the mean to `+0.0771` nats, unadjusted single-fold `p=0.3809`; dropping `stablelm3_3b` [`-0.5120`] yields `+0.3613` nats, unadjusted exploratory single-fold `p=0.0195`, not adjusted across `11` LOLO folds).

---

## 1. Formal Estimands, Matched-Budget Policy Equations & Provenance

### 1.1 Formal `2×2` Crossover Estimand, Aggregation Hierarchy & Exact `FP64` `KL`

1. **Four-Cell `2×2` Design & Aggregation Order (`layer -> query -> cell -> lineage`):** For context-pair $(\text{EN}, L)$ ($L=\text{RU}$ with `NonLat1 = Cyr1` in primary `EN × RU`; $L=\text{ZH}$ with `NonLat1 = CJK1` in secondary `EN × ZH`), each split (`mid_evict` and `inside_rec`) evaluates $N_{\text{cell}} = 24$ balanced queries per cell ($4 \times 24 = 96$ queries/model/split) across the four cells $(c, v) \in \{\text{EN}, L\} \times \{\text{Lat1}, \text{NonLat1}\}$. Within each cell, matched cross-script pairs satisfy $\text{Hamming}(\text{prefix}_{c,\text{Lat1},q}, \text{prefix}_{c,\text{NonLat1},q}) = 1$ (differing exclusively at target value index $i^\star_q$) and $\Delta L = 0$.
   - **Retention outcome (`Y = ret`):** On lineage $g$, layer $\ell \in \{1,\dots,L_g\}$, and query $q$, policy $p$ retains index set $\mathcal{K}_{g,\ell,q}^{(p)} \subset \{0,\dots,T-1\}$ ($|\mathcal{K}_{g,\ell,q}^{(p)}| = K = 502$). Query-level retention is $r_{g,c,v,q}^{(p)} = \frac{1}{L_g}\sum_{\ell=1}^{L_g} \mathbf{1}[i^\star_q \in \mathcal{K}_{g,\ell,q}^{(p)}] \in [0,1]$, averaged over $q=1\dots N_{\text{cell}}$ to form cell mean $\bar{Y}_{g,c,v}^{(p)}$ (`1.00 = 100 pp`).
   - **Distributional distortion outcome (`Y = KL`, nats):** At the final next-token prediction position following suffix `query_ids`, let $z_{g,c,v,q}^{\text{ref}}, z_{g,c,v,q}^{(p)} \in \mathbb{R}^{|\mathcal{V}_g|}$ denote raw next-token logits under the un-evicted full `FP16` cache ($K=1536$) and policy-$p$ evicted cache ($K=502$), respectively. Individual per-query divergence is evaluated via full-vocabulary `FP64` shift-stabilized `log_softmax` with **zero $\varepsilon$ smoothing**:
     $$\text{KL}_{g,c,v,q}^{(p)} = D_{\text{KL}}\!\bigl(P_{\text{full}}(\cdot \mid x_q) \,\|\, Q_p(\cdot \mid x_q)\bigr) = \sum_{w \in \mathcal{V}_g} P_{\text{full}}(w \mid x_q)\bigl[\log P_{\text{full}}(w \mid x_q) - \log Q_p(w \mid x_q)\bigr] \ge 0,$$
     and averaged over $q=1\dots N_{\text{cell}}$ to obtain cell mean $\bar{Y}_{g,c,v}^{(p)} \ge 0$.
   - **Signed `2×2` Script-Switch Crossover Operator $D_Y$ vs Unnormalized $\text{DiD}_Y = 2 D_Y$:** Defining forward switch $\Delta_{\text{EN}}(Y) = \bar{Y}_{\text{EN},\text{NonLat1}} - \bar{Y}_{\text{EN},\text{Lat1}}$ and reverse switch $\Delta_L(Y) = \bar{Y}_{L,\text{Lat1}} - \bar{Y}_{L,\text{NonLat1}}$, the prespecified lineage-level **signed script-switch crossover contrast** is:
     $$D_{Y,g}^{(p)} = \frac{1}{2}\bigl(\Delta_{\text{EN}}(Y) + \Delta_L(Y)\bigr) = \frac{(\bar{Y}_{\text{EN},\text{NonLat1}} - \bar{Y}_{\text{EN},\text{Lat1}}) + (\bar{Y}_{L,\text{Lat1}} - \bar{Y}_{L,\text{NonLat1}})}{2}, \qquad \text{DiD}_{Y,g}^{(p)} = 2 D_{Y,g}^{(p)}.$$
     **Lineage $g \in \{1,\dots,G\}$ is the sole inferential unit** for all exact $2^G$ paired sign-flip tests (`H1`: $\Delta D_{\text{ret},g} = D_{\text{ret},g}^{(\text{snapkv\_w32})} - D_{\text{ret},g}^{(\text{h2o})}$; `H2`: $D_{\text{ret},g}^{(\text{keyl2\_min})} - D_{\text{ret},g}^{(\text{h2o})}$; `H3`: $D_{\text{KL},g}^{(\text{snapkv\_w32})} - D_{\text{KL},g}^{(\text{h2o})}$ on `inside_rec`, $G=11$ lineages). While every individual $\text{KL}_{g,c,v,q}^{(p)} \ge 0$, the crossover contrast $D_{\text{KL},g}^{(p)}$ is a signed difference between script-switched and in-script cells: on `mid_evict`, $D_{\text{KL}}^{(\text{h2o})} = -0.4252$ nats is negative, **consistent with** higher script-switch target survival (`+22.45 pp` under `H2O`) reducing target-loss `KL` distortion relative to in-script cells (alongside any background cache-redistribution differences).

### 1.2 Exact Matched-Budget (`K=502`) Policy Equations, `inside_rec` Geometry & Ordered Telescoping

1. **Exact Uniform Protected Set & Scoring Equations (`T = 1536, K = 502`):** All **`6` live-decoded scored policies** (`h2o_502`, `h2o_w32_502`, `snapkv_w32_502`, `tova_502`, `keyl2_min_502`, `keyl2_max_502`) and all **`4` zero-decode window-sweep policies** (`h2o_w8_502`, `snapkv_w8_502`, `h2o_w64_502`, `snapkv_w64_502`) preserve the identical protected set $S_{\text{protect}} = [0..3] \cup [1287..1535]$ ($S=4$ sinks + $R=249$ recent = $253$ tokens) and select $A = 249$ middle tokens from the **identical** candidate pool $U = [4, 1287)$ ($|U| = 1283$), preserving original uncompacted RoPE `position_ids` and breaking exact score ties by ascending token index $j$. Let $A^{(\ell, h)}_{t, j}$ denote causal post-softmax attention probability from prefix query $t$ to key $j \le t$ in layer $\ell$, query head $h \in \{1,\dots,H_q\}$, and $k^{(\ell, m)}_j \in \mathbb{R}^d$ denote the post-RoPE key vector in KV head $m \in \{1,\dots,H_{kv}\}$:
   - **`h2o_502`:** $s_j^{(\text{h2o})} = \sum_{h=1}^{H_q} \sum_{t=j}^{T-1} A^{(\ell, h)}_{t, j}$, top-$A$ descending $(-s_j, j)$ on $U$.
   - **`h2o_wW_502` ($W \in \{8, 32, 64\}$) & `tova_502` ($W = 1$):** $s_j^{(W)} = \sum_{h=1}^{H_q} \sum_{t=\max(j, T-W)}^{T-1} A^{(\ell, h)}_{t, j}$, top-$A$ descending $(-s_j, j)$ on $U$.
   - **`snapkv_wW_502` ($W \in \{8, 32, 64\}$):** 1D average pooling (`kernel_size = 5, stride = 1, zero_padding = 2, count_include_pad = True`, exact NumPy/PyTorch `F.avg_pool1d` equivalence) applied strictly to the middle slice $U = [4, 1287)$: $\tilde{s}_{4+u}^{(W)} = \frac{1}{5}\sum_{\delta=-2}^{2} \hat{s}_{u+\delta}^{(W)}$ for $u \in \{0,\dots,1282\}$, where $\hat{s}_r^{(W)} = s_{4+r}^{(W)}$ if $0 \le r < 1283$ and $0$ otherwise; top-$A$ descending $(-\tilde{s}_j, j)$ on $U$.
   - **`keyl2_min_502` (Devoto et al., EMNLP 2024, `arXiv:2406.11430`) & `keyl2_max_502` (opposite-direction high-norm negative control):** $s_j^{(\text{L2})} = \frac{1}{H_{kv}}\sum_{m=1}^{H_{kv}} \|k^{(\ell, m)}_j\|_2$. Devoto et al. (2024) establish that keys with **low** $\|k\|_2$ carry **high** future attention mass and therefore prescribe **keeping keys with the lowest $L_2$ norms** (evicting high-norm keys): `keyl2_min_502` selects the $A=249$ **smallest** norms $(+s_j^{(\text{L2})}, j)$ on $U$, whereas `keyl2_max_502` selects the $A=249$ **largest** norms $(-s_j^{(\text{L2})}, j)$ as an exploratory opposite-direction negative control.
   - **`streaming_502` (`7`th live-decoded policy; by-construction zero-score recency floor):** $\mathcal{K}_{\text{stream}} = [0..3] \cup [1038..1535]$ ($S=4 + \text{last } 498$, $A=0$), guaranteeing $r_q^{(\text{stream})} \equiv 0$ and $D_{\text{ret}}^{(\text{stream})} \equiv 0.0$ on `mid_evict` ($d_{\text{mid}} \in \{550, 650, 820\} > 498$).
2. **Expanded-Query Window-Disjoint `inside_rec` Control (`4×` `#19` Within-Model Query Count; `G=11` Lineages):** `n_pairs_rec = 12` (`24` queries/cell = `96` queries/panel, vs `24` queries/panel in `#19`; inferential sample size remains $G=11$ lineages) placed at exact $d_{\text{rec}} \in \{100, 140, 180\}$. Across all **`3,360` archived `inside_rec` queries** (`35` evaluated model-language panels × `96` queries = `18` `EN × RU` panels [`16` primary + `2` SWA controls] + `17` `EN × ZH` pool-eligible panels [`15` primary + `2` SWA controls]; `11 × 96 = 1,056` queries inside primary gated `EN × RU`), `d_val` takes exact values `[100, 140, 180] ⊂ (64, 249)`, `min_retain = 1.000000`, $\max |D_{\text{ret}}| = 0.0e+00$, and cross-script observation-window $\text{Hamming}(\text{prefix}[T-64:T]) = 0$ (enforced by `build_evict_policy_2x2_items` asserting `diffs_ln == [T - d_val]` with `T - d_val <= 1436 < 1472 = T - 64`, recorded in `shard_level_invariant_verification`; note that zero token-ID Hamming distance inside `[T-64:T]` prevents direct target-token overlap with the observation window, though contextualized hidden states inside `[T-64:T]` still attend causally to earlier position $i^\star_q$). Note that $D_{\text{ret}} \equiv 0$ does **not** imply $D_{\text{KL}} = 0$ (e.g., `H2O` `+0.1803`, `SnapKV_w32` `+0.4623`, `Streaming_502` `+1.1167` nats on `inside_rec`), because evicting `1,034` surrounding middle tokens alters softmax normalization and contextual value mixing at decode time even when the target value token itself is kept in $R=249$; `H3` tests whether `SnapKV_w32` and `H2O` **differ** in that non-target background distortion.
3. **Ordered Algebraic Path Telescoping (`max |err| = 2.220e-16 <= 1e-12`):**
   $$D(\text{snapkv}_{W=32}) - D(\text{h2o}) = \bigl[D(\text{h2o}_{W=32}) - D(\text{h2o})\bigr] + \bigl[D(\text{snapkv}_{W=32}) - D(\text{h2o}_{W=32})\bigr].$$
   This identity is an **exact ordered algebraic path decomposition** (`H2O -> H2O_w32 -> SnapKV_w32`, verified to IEEE-754 `FP64` machine precision across all lineages), **not** an orthogonal $2\times 2$ causal separation of windowing and pooling (since unwindowed prefix-global pooling `snapkv_full` is not part of the path).
4. **Artifact SHA-256 Provenance & Reproducible CLI Entry Points:**
   - `prespec`: `dac2b223f5acc42fd2ff763995c2994e075fa8f37452de72fa5ff2a19e3f2048` · `design_consilium`: `8a9157e26464b6be8c2909de9fe5901df239258475b6a3e474804e066dc94ee9` · `reused_tokenizer_census`: `e56d9c8c437a3b0660b179a0b21564b6792042798aad2da68d825d47665a9d73`
   - `empirical`: `4c37115820cfe6a9d3692502d71ae6f5e94fad21ad7a1bb6e42a03a4597b5a2f` · `sensitivity`: `a3d8f7c344b1cf24e44da38f7017dd922fe3e82178f7efa4dc7c34bc62110829`
   - `omri_bundle` (`56` modules): `a1f4ca8f03b3eb6cd60bd7ceba45d460992a64a4a3909bb1c3ad7d8c2a8a6267` · `pip_freeze_sha256` (`1` shared `706`-pkg list): `79e66dc68cafeb2e8208f53f66fc85341031e654e7d58799ea1f63688f3fa63e`
   - **CLI / Reproduction:** `python -m omri.cli --evict-policy-x-script-mri` (single-model/offline JSONL verifier); `python -B scripts/omri_p20_02_run_colab_t4_fleet.py` (20-shard Colab T4 runner); `python -B scripts/omri_p20_02b_aggregate.py` (shard aggregator & invariant checker); `python -B scripts/omri_p20_03_compile.py` (zero-hardcoded manuscript compiler).

---

## 2. Cohort & Per-Policy `4`-Policy Hook-vs-Eager Fidelity Audit

### Table 1. Full `20`-Model Cohort (`16` Primary + `4` Controls), `100% cuda:0` Zero-Offload Placement & `4`-Cell Gates (`>=24/32 ✓`)

| Lineage (`model_id`) | Group (`arch_tag`) | (`h_kv`, `d`, `L`) | VRAM MiB / Offload | `EN×RU` Pool (`M_pair`) | `EN×ZH` Pool (`M_pair`) | `EN×RU` Gate `/32` (`EL/EC/RL/RC`) | `EN×ZH` Gate `/32` (`EL/EJ/ZL/ZJ`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `bloomz_3b` (`bigscience/bloomz-3b`) | `primary_G_kv [MHA_ALiBi]` | (32,80,30) | 7170 / 0 (0 B CPU) | `M=16` | `M=16` | 27/31/32/25 (`✓`) | 30/31/32/32 (`✓`) |
| `danube3_4b` (`h2oai/h2o-danube3-4b-chat`) | `primary_G_kv [GQA]` | (8,120,24) | 11661 / 0 (0 B CPU) | `M=16` | `M=16` | 31/32/32/32 (`✓`) | 32/32/32/32 (`✓`) |
| `deepseek_7b` (`deepseek-ai/deepseek-llm-7b-chat`) | `primary_G_kv [MHA]` | (32,128,30) | 14262 / 0 (0 B CPU) | `M=16` | `M=16` | 32/32/31/32 (`✓`) | 32/32/32/32 (`✓`) |
| `falcon3_3b` (`tiiuae/Falcon3-3B-Instruct`) | `primary_G_kv [GQA]` | (4,256,22) | 7581 / 0 (0 B CPU) | `M=16` | `M=16` | 0/0/13/19 (`✗`) | 0/4/6/11 (`✗`) |
| `gemma1_2b` (`unsloth/gemma-2b-it`) | `primary_G_kv [MQA]` | (1,256,18) | 5637 / 0 (0 B CPU) | `M=16` | `M=16` | 31/20/32/20 (`~`) | 31/28/28/25 (`✓`) |
| `granite33_2b` (`ibm-granite/granite-3.3-2b-instruct`) | `primary_G_kv [GQA]` | (8,64,40) | 11194 / 0 (0 B CPU) | `M=16` | `M=16` | 32/32/32/32 (`✓`) | 32/32/32/32 (`✓`) |
| `llama32_3b` (`unsloth/Llama-3.2-3B-Instruct`) | `primary_G_kv [GQA]` | (8,128,28) | 9712 / 0 (0 B CPU) | `M=16` | `M=16` | 32/32/16/32 (`~`) | 32/32/32/32 (`✓`) |
| `mistral_7b` (`unsloth/mistral-7b-instruct-v0.3`) | `primary_G_kv [GQA]` | (8,128,32) | 14390 / 0 (0 B CPU) | `M=16` | `M=16` | 32/32/32/32 (`✓`) | 32/32/32/32 (`✓`) |
| `nemotron4_4b` (`nvidia/Nemotron-Mini-4B-Instruct`) | `primary_G_kv [GQA]` | (8,128,32) | 11846 / 0 (0 B CPU) | `M=16` | `M=16` | 32/32/32/32 (`✓`) | 32/32/32/32 (`✓`) |
| `olmo2_1b` (`allenai/OLMo-2-0425-1B-Instruct`) | `primary_G_kv [MHA]` | (16,128,16) | 4245 / 0 (0 B CPU) | `M=16` | `M=13` | 32/32/28/4 (`~`) | 32/32/30/12 (`~`) |
| `phi4_mini` (`microsoft/Phi-4-mini-instruct`) | `primary_G_kv [GQA]` | (8,128,32) | 11182 / 0 (0 B CPU) | `M=16` | `M=16` | 32/32/32/32 (`✓`) | 32/32/32/32 (`✓`) |
| `qwen3_4b` (`Qwen/Qwen3-4B`) | `primary_G_kv [GQA]` | (8,128,36) | 13576 / 0 (0 B CPU) | `M=16` | `M=16` | 32/21/32/32 (`~`) | 32/32/32/32 (`✓`) |
| `sarashina22_3b` (`sbintuitions/sarashina2.2-3b-instruct-v0.1`) | `primary_G_kv [GQA]` | (8,160,32) | 9219 / 0 (0 B CPU) | `M=16` | `M=16` | 32/32/32/32 (`✓`) | 32/32/31/27 (`✓`) |
| `smollm3_3b` (`HuggingFaceTB/SmolLM3-3B`) | `primary_G_kv [GQA]` | (4,128,36) | 8831 / 0 (0 B CPU) | `M=16` | `M=16` | 32/32/32/32 (`✓`) | 32/32/32/32 (`✓`) |
| `stablelm3_3b` (`stabilityai/stablelm-zephyr-3b`) | `primary_G_kv [MHA]` | (32,80,32) | 10914 / 0 (0 B CPU) | `M=16` | `M=3` [inelig] | 31/31/32/27 (`✓`) | — |
| `yi15_6b` (`01-ai/Yi-1.5-6B-Chat`) | `primary_G_kv [GQA]` | (4,128,32) | 12030 / 0 (0 B CPU) | `M=16` | `M=16` | 32/32/32/32 (`✓`) | 32/31/32/32 (`✓`) |
| `gemma2_2b_swa` (`unsloth/gemma-2-2b-it`) | `swa_control [GQA_Softcap_SWA]` | (4,256,26) | 6244 / 0 (0 B CPU) | `M=16` | `M=16` | 32/32/32/32 (`✓`) | 31/28/32/32 (`✓`) |
| `gemma3_4b_swa` (`unsloth/gemma-3-4b-it`) | `nonfinite_fp16_control [GQA_Softcap_SWA] [NaN‡]` | (4,256,34)* | 8539 / 0 (0 B CPU) | `M=16` | `M=16` | 0/0/0/0 (`✗`) | — |
| `mamba2_0kv` (`AntonV/mamba2-2.7b-hf`) | `zero_kv_control [SSM_ZeroKV]` | zero-KV (SSM) | 5457 / 0 (0 B CPU) | `M=16` | — | — | — |
| `starcoder2_3b_swa` (`bigcode/starcoder2-3b`) | `swa_control [GQA_SWA]` | (2,128,30) | 9413 / 0 (0 B CPU) | `M=16` | `M=16` | 32/29/32/32 (`✓`) | 32/32/32/30 (`✓`) |

*Symbols & Gate Legend: Each `Gate /32` column reports exact-match full-cache (`K=1536`) top-1 hits out of `32` disjoint gate queries (`seed=20270107`) per cell (`EL/EC/RL/RC` = `EN__Lat1 / EN__Cyr1 / RU__Lat1 / RU__Cyr1`; `EL/EJ/ZL/ZJ` = `EN__Lat1 / EN__CJK1 / ZH__Lat1 / ZH__CJK1`). `✓` = passes strict prespecified 4-cell competence gate (`all 4 cells >= 24/32` AND `all_finite=True`; enters primary `Holm(3)` if in `primary_G_kv`); `~` = fails `>=24/32` in at least one cell (`EN×RU`: `gemma1_2b min-cell 20/32, llama32_3b min-cell 16/32, olmo2_1b min-cell 4/32, qwen3_4b min-cell 21/32`) while still passing relaxed 4-cell mean `>= 60%` (`marked [ng]` in Table 3, included in `relaxed_mean60_primary`); `✗` = fails both strict and relaxed gates (`falcon3_3b 0/0/13/19`, `marked [ng]`, included in `all_finite_primary`); `[inelig]` = fails outcome-blind `M_pair >= 12` single-token pool check; `*` = `gemma3_4b_swa` hybrid `5:1` local-SWA/global `34`-layer cache; `[NaN‡]` = prespecified `FP16` non-finite overflow control (`gemma3_4b_swa`).*

### Table 2. Prerequisite `4`-Policy Hook-vs-Native `eager` Audit Summary (`8` Prompts × `18` Audited KV Models = `17` Finite-`eager` + `1` `nemotron4_4b` `FP32`-Attn Check, Outside `Holm(3)`)

| Audited Policy (`K=502`) | `n` (Finite-`eager`) | Max `\|Δs\|` | Mean `Rel L1` | Keep-Set Jaccard (Mean / Min) | Survival Agree | `D_KL(Q_eager \| Q_hook)` (Mean / Max, nats) | Pre-Fallback Max `\|ΔD_ret\|` / `\|ΔD_KL\|` | Certified (`>=0.99 & <=1e-3`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`h2o_502`** | 17 | `7.03e+01` | `9.61e-04` | **`0.99838`** / `0.98812` | **`99.90%`** | `1.09e-03` / `3.77e-02` | `0.01667` / `9.39e-02` | `12/17` |
| **`h2o_w32_502`** | 17 | `6.06e+00` | `1.65e-03` | **`0.99813`** / `0.97638` | **`99.79%`** | `1.97e-02` / `2.27e+00` | `0.02344` / `4.41e-01` | `10/17` |
| **`snapkv_w32_502`** | 17 | `6.06e+00` | `1.65e-03` | **`0.99846`** / `0.97638` | **`99.90%`** | `4.81e-03` / `4.27e-01` | `0.01136` / `3.76e-01` | `12/17` |
| **`tova_502`** | 17 | `4.16e-01` | `2.46e-03` | **`0.99834`** / `0.98419` | **`99.87%`** | `3.29e-03` / `2.79e-01` | `0.01562` / `3.13e-01` | `10/17` |
| `h2o_502` (`nemotron4_4b` vs `FP32`-attn `eager`) | 1 (raw_nf=0) | `6.58e+00` | `3.47e-04` | `0.99941` / `0.99602` | `100.00%` | `2.67e-05` / `9.57e-05` | `0.00000` / `2.16e-03` | `True` |
| `h2o_w32_502` (`nemotron4_4b` vs `FP32`-attn `eager`) | 1 (raw_nf=0) | `5.34e-01` | `9.50e-04` | `0.99866` / `0.99206` | `100.00%` | `4.47e-03` / `3.43e-02` | `0.00000` / `3.76e-02` | `False` |
| `snapkv_w32_502` (`nemotron4_4b` vs `FP32`-attn `eager`) | 1 (raw_nf=0) | `5.34e-01` | `9.50e-04` | `0.99908` / `0.99206` | `100.00%` | `4.96e-04` / `2.89e-03` | `0.00000` / `7.31e-03` | `True` |
| `tova_502` (`nemotron4_4b` vs `FP32`-attn `eager`) | 1 (raw_nf=0) | `7.55e-02` | `2.01e-03` | `0.99835` / `0.98812` | `100.00%` | `5.40e-04` / `3.01e-03` | `0.00000` / `2.38e-02` | `True` |

*Notes: (1) The top `4` rows summarize the **`17` finite-`FP16`-`eager` models** (`nemotron4_4b` is excluded from `n=17` and shown separately in the bottom `4` in-shard `FP32`-attention `eager` rows; raw `Max |Δs|` reflects cumulative `FP32` vs `FP16` score sums across up to `1,536 × H_q` queries, normalized by `Mean Rel L1 <= 2.46e-03`). Per-policy certification counts (`12/17, 10/17, 12/17, 10/17`) intersect in the exact **`5/17` `PASS_ALL4` set `['bloomz_3b', 'falcon3_3b', 'olmo2_1b', 'phi4_mini', 'starcoder2_3b_swa']`** (all `5` certified against unmodified `eager`). (2) **Non-circular post-fallback scorer accounting across the `G=11` primary gated lineages:** `Pre-Fallback Max |ΔD_KL|` (up to `0.44` nats) measures rejected `hook` runs **before fallback** on models that were consequently **not** scored by `hook` in Sections 3–4. Post-fallback: (a) **`5/11` gated lineages** (`['danube3_4b', 'granite33_2b', 'sarashina22_3b', 'smollm3_3b', 'stablelm3_3b']`) ran **unmodified HuggingFace `eager`** directly (`obs72 = 0.00e+00` across all `9` unmodified-`eager` fallbacks; the global `18`-model observer maximum `1.22e-04` occurred on ALiBi `bloomz_3b`); (b) **`2/11` gated lineages** (`['bloomz_3b', 'phi4_mini']`) ran **`all-4`-certified `hook`** — note that prompt-level `mean KL <= 1e-3` certification does not bound derived `2×2` `D_KL` to `1e-3`: measured `hook`-vs-unmodified-`eager` `|ΔD_ret|` is `1.67 pp` (`bloomz_3b`) and `0.00 pp` (`phi4_mini`), while `4`-policy `|ΔD_KL|` is **`2.04e-02`** (`bloomz_3b`; `1.07e-02` on `h2o_502/snapkv_w32_502`) and **`1.86e-02`** (`phi4_mini`; `2.18e-03` on `h2o_502/snapkv_w32_502`); (c) **`3/11` `6B–7B` gated lineages** (`['deepseek_7b', 'mistral_7b', 'yi15_6b']`) ran per-head `FP16` **`eager_h1`** (`0/3` hook-certified; `Layer-0 l0 = 0.0`, `72`-token full-depth probe `max |Δs| = 8.40e-02` across `deepseek_7b=2.42e-02 (30L), mistral_7b=3.36e-02 (32L), yi15_6b=8.40e-02 (32L)` vs all-`17`-probed max `1.20e-01` on `qwen3_4b`; full `T=1536` `D`-level `eager_h1`-vs-unmodified-`eager` discrepancy is unmeasured due to `15 GiB` T4 `output_attentions=True` VRAM limits, safeguarded by `drop_eager_h1_audited_3_models` at `G=8`); and (d) **`1/11` gated lineage (`nemotron4_4b`)** ran `FP32` `hook`, where `FP32`-attention `eager` certified `3/4` policies (`h2o_502`, `snapkv_w32_502`, `tova_502`, `|ΔD_KL| <= 7.31e-03` nats on `h2o_502/snapkv_w32_502`) while **`h2o_w32_502` failed `KL <= 1e-3`** (`mean KL = 4.47e-03`, `8`-prompt audit `|ΔD_KL| = 3.76e-02` nats, which is `31.0%` of `|H3(nemotron4_4b)| = 0.1213` nats so `nemotron4_4b`'s individual `H3 = -0.1213` nats sits near audit drift; `H1/H2` and `h2o_w32_502` telescoping are safeguarded by `drop_nemotron4_4b` at `G=10`).*

### Table 2b. Per-Model `4`-Policy Audit & Fallback Trigger Ledger (All `18` Audited KV Models: `17` Finite-`eager` + `1` `nemotron4_4b` `FP16` Overflow)

| `family_id` | `arch_tag` | Ref. Backend (`obs72` / `h1_max`) | Worst-4 `Mean Jaccard` | Worst-4 `Mean KL` (nats) | `H2O / W32 / SnapKV / TOVA` Jaccard | Raw NF | Trigger Reason | Selected Scorer |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `bloomz_3b` | `MHA_ALiBi` | `eager` (`1.22e-04`) | `0.99790` | `3.47e-04` | `0.9979 / 0.9997 / 0.9996 / 0.9997` | `0` | `PASS_ALL4_VS_UNMODIFIED_EAGER` | **`hook`** |
| `danube3_4b` | `GQA` | `eager` (`0.00e+00` / `4.71e-02`) | `0.99841` | `2.04e-03` | `0.9987 / 0.9984 / 0.9988 / 0.9984` | `0` | `ANY_POL_KL_GT_1EM3` | **`eager`** |
| `deepseek_7b` | `MHA` | `eager_h1` (`0.00e+00` / `2.42e-02`) | `0.99721` | `2.67e-02` | `0.9984 / 0.9972 / 0.9982 / 0.9979` | `0` | `ANY_POL_KL_GT_1EM3` | **`eager_h1`** |
| `falcon3_3b` | `GQA` | `eager` (`0.00e+00` / `3.06e-02`) | `0.99824` | `4.49e-04` | `0.9986 / 0.9982 / 0.9987 / 0.9984` | `0` | `PASS_ALL4_VS_UNMODIFIED_EAGER` | **`hook`** |
| `gemma1_2b` | `MQA` | `eager` (`0.00e+00` / `1.04e-02`) | `0.99834` | `1.52e-03` | `0.9983 / 0.9985 / 0.9988 / 0.9989` | `0` | `ANY_POL_KL_GT_1EM3` | **`eager`** |
| `gemma2_2b_swa` | `GQA_Softcap_SWA` | `eager` (`0.00e+00` / `1.08e-02`) | `0.99777` | `5.03e-03` | `0.9978 / 0.9978 / 0.9980 / 0.9978` | `0` | `ANY_POL_KL_GT_1EM3` | **`eager`** |
| `granite33_2b` | `GQA` | `eager` (`0.00e+00` / `7.06e-02`) | `0.99710` | `2.76e-03` | `0.9977 / 0.9971 / 0.9977 / 0.9976` | `0` | `ANY_POL_KL_GT_1EM3` | **`eager`** |
| `llama32_3b` | `GQA` | `eager` (`0.00e+00` / `5.44e-02`) | `0.99814` | `3.94e-03` | `0.9984 / 0.9981 / 0.9984 / 0.9984` | `0` | `ANY_POL_KL_GT_1EM3` | **`eager`** |
| `mistral_7b` | `GQA` | `eager_h1` (`0.00e+00` / `3.36e-02`) | `0.99854` | `1.16e-03` | `0.9988 / 0.9985 / 0.9988 / 0.9986` | `0` | `ANY_POL_KL_GT_1EM3` | **`eager_h1`** |
| `nemotron4_4b` | `GQA` | `eager_fp16 [overflow; see Table 2 FP32-attn]` (`0.00e+00` / `0.00e+00`) | `0.41291` | `4.01e+00` | `0.5777 / 0.4129 / 0.4218 / 0.4271` | `14,048,808,960` | `FP16_EAGER_OVERFLOW_RETAIN_HOOK` | **`hook`** |
| `olmo2_1b` | `MHA` | `eager` (`0.00e+00` / `1.50e-02`) | `0.99882` | `4.23e-04` | `0.9993 / 0.9990 / 0.9991 / 0.9988` | `0` | `PASS_ALL4_VS_UNMODIFIED_EAGER` | **`hook`** |
| `phi4_mini` | `GQA` | `eager` (`0.00e+00` / `6.38e-02`) | `0.99846` | `4.00e-04` | `0.9987 / 0.9985 / 0.9989 / 0.9987` | `0` | `PASS_ALL4_VS_UNMODIFIED_EAGER` | **`hook`** |
| `qwen3_4b` | `GQA` | `eager` (`0.00e+00` / `1.20e-01`) | `0.99712` | `2.87e-01` | `0.9982 / 0.9971 / 0.9975 / 0.9976` | `0` | `ANY_POL_KL_GT_1EM3` | **`eager`** |
| `sarashina22_3b` | `GQA` | `eager` (`0.00e+00` / `2.75e-02`) | `0.99762` | `7.14e-02` | `0.9981 / 0.9978 / 0.9981 / 0.9976` | `0` | `ANY_POL_KL_GT_1EM3` | **`eager`** |
| `smollm3_3b` | `GQA` | `eager` (`0.00e+00` / `3.99e-02`) | `0.99814` | `1.09e-03` | `0.9985 / 0.9981 / 0.9988 / 0.9986` | `0` | `ANY_POL_KL_GT_1EM3` | **`eager`** |
| `stablelm3_3b` | `MHA` | `eager` (`0.00e+00` / `3.83e-02`) | `0.99817` | `2.50e-03` | `0.9983 / 0.9982 / 0.9986 / 0.9985` | `0` | `ANY_POL_KL_GT_1EM3` | **`eager`** |
| `starcoder2_3b_swa` | `GQA_SWA` | `eager` (`0.00e+00` / `4.17e-02`) | `0.99785` | `9.37e-04` | `0.9984 / 0.9981 / 0.9978 / 0.9982` | `0` | `PASS_ALL4_VS_UNMODIFIED_EAGER` | **`hook`** |
| `yi15_6b` | `GQA` | `eager_h1` (`0.00e+00` / `8.40e-02`) | `0.99789` | `3.90e-02` | `0.9983 / 0.9979 / 0.9979 / 0.9981` | `0` | `ANY_POL_KL_GT_1EM3` | **`eager_h1`** |

*Note on `nemotron4_4b` row in Table 2b: At short probe length `T=72`, `nemotron4_4b` `FP16 eager` has `0` non-finite entries (`obs72 = 0.00e+00`, `h1_max = 0.00e+00`); `FP16` pre-scale `Q·K^T` overflow (`14,048,808,960` non-finite entries) arises only at full `T=1536`, causing the corrupted `eager_fp16` reference `Worst-4 Mean Jaccard = 0.41291` (`Worst-4 Mean KL = 4.01e+00`), whereas against finite `FP32`-attention `eager` (Table 2 bottom 4 rows), all four policy-mean Jaccards are `>= 0.99835` (minimum single-prompt Jaccard `0.98812` on `tova_502`; `h2o_w32_502` nevertheless fails `mean KL <= 1e-3`).*

---

## 3. Primary `EN × RU` Policy Family Outcomes & Clean `Holm(3)` Inference

*(Units in Sections 3–4: retention contrasts `D_ret` are reported in percentage points `pp` [`+22.45 pp ≡ +0.2245` retention fraction] in Tables 3, 5a, 6 and as raw fractions `[−1, +1]` in Tables 4, 5b, Appendices A–B; KL contrasts `D_KL` are in `nats` throughout.)*

### Table 3. Per-Lineage `EN × RU` `7`-Policy `mid_evict` `D_retain` (`pp`), `H1/H2`, Window-Disjoint `inside_rec` `D_KL` (`H3`, nats) & `D_key_l2_z`

| `family_id` | `H2O` `D_ret` (pp) | `H2O_w32` `D_ret` | `SnapKV_w32` `D_ret` | `TOVA` `D_ret` | `KeyL2_min` `D_ret` | `KeyL2_max` `D_ret` | `Stream` `D_ret` | `H1` `Snap-H2O` (pp) | `H2` `KL2min-H2O` (pp) | `inside_rec` `D_KL` `H2O / Snap` (`H3`) | `D_key_l2_z` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `bloomz_3b` | `+20.83` | `+19.31` | `+0.69` | `+8.19` | `+5.97` | `+2.64` | `+0.00` | **`-20.14`** | **`-14.86`** | `+1.9047` / `+2.3697` (`+0.4650`) | `-0.043` |
| `danube3_4b` | `+34.64` | `+28.65` | `+4.69` | `+18.75` | `+18.58` | `+0.52` | `+0.00` | **`-29.95`** | **`-16.06`** | `-0.0050` / `+0.3555` (`+0.3604`) | `-0.371` |
| `deepseek_7b` | `+27.71` | `+20.69` | `+2.50` | `+15.35` | `+7.92` | `-0.62` | `+0.00` | **`-25.21`** | **`-19.79`** | `+0.0083` / `+2.3388` (`+2.3304`) | `-0.257` |
| `falcon3_3b` [ng] | `+12.41` | `+7.86` | `+0.47` | `+7.20` | `+12.78` | `+0.85` | `+0.00` | **`-11.93`** | **`+0.38`** | `+0.0237` / `-0.3531` (`-0.3768`) | `-0.266` |
| `gemma1_2b` [ng] | `+5.67` | `+7.52` | `+1.50` | `+1.50` | `+2.31` | `-0.46` | `+0.00` | **`-4.17`** | **`-3.36`** | `+0.2141` / `+0.4486` (`+0.2345`) | `-0.119` |
| `granite33_2b` | `+22.55` | `+13.80` | `+2.19` | `+12.14` | `+10.83` | `-1.15` | `+0.00` | **`-20.36`** | **`-11.72`** | `+0.0003` / `+0.0789` (`+0.0786`) | `-0.202` |
| `llama32_3b` [ng] | `+14.06` | `+6.70` | `+1.49` | `+6.40` | `+5.06` | `+0.15` | `+0.00` | **`-12.57`** | **`-9.00`** | `+0.0584` / `-0.1887` (`-0.2472`) | `-0.066` |
| `mistral_7b` | `+24.87` | `+19.86` | `+0.72` | `+12.37` | `+8.72` | `-0.07` | `+0.00` | **`-24.15`** | **`-16.15`** | `-0.0013` / `-0.0059` (`-0.0045`) | `-0.145` |
| `nemotron4_4b` | `+13.28` | `+11.85` | `+1.11` | `+4.17` | `+4.36` | `+0.00` | `+0.00` | **`-12.17`** | **`-8.92`** | `+0.0546` / `-0.0668` (`-0.1213`) | `-0.092` |
| `olmo2_1b` [ng] | `+17.58` | `+18.62` | `+2.47` | `+13.93` | `+3.12` | `-6.25` | `+0.00` | **`-15.10`** | **`-14.45`** | `-0.0706` / `+0.2299` (`+0.3004`) | `-0.183` |
| `phi4_mini` | `+22.98` | `+13.93` | `+0.52` | `+11.72` | `+8.59` | `-0.26` | `+0.00` | **`-22.46`** | **`-14.39`** | `-0.0092` / `+0.0604` (`+0.0696`) | `-0.272` |
| `qwen3_4b` [ng] | `+18.40` | `+9.95` | `+0.81` | `+9.90` | `+7.47` | `+2.37` | `+0.00` | **`-17.59`** | **`-10.94`** | `+0.0694` / `-0.0170` (`-0.0863`) | `-0.034` |
| `sarashina22_3b` | `+19.53` | `+18.88` | `+1.95` | `+13.87` | `+11.85` | `-0.98` | `+0.00` | **`-17.58`** | **`-7.68`** | `+0.0368` / `+0.2156` (`+0.1788`) | `-0.250` |
| `smollm3_3b` | `+21.06` | `+12.96` | `+2.60` | `+8.97` | `+4.17` | `-0.29` | `+0.00` | **`-18.46`** | **`-16.90`** | `+0.0227` / `+0.2137` (`+0.1911`) | `-0.183` |
| `stablelm3_3b` | `+17.71` | `+10.81` | `-0.20` | `+8.27` | `+5.73` | `-0.13` | `+0.00` | **`-17.90`** | **`-11.98`** | `-0.0245` / `-0.5365` (`-0.5120`) | `-0.394` |
| `yi15_6b` | `+21.81` | `+17.64` | `+1.95` | `+10.61` | `+5.47` | `-0.98` | `+0.00` | **`-19.86`** | **`-16.34`** | `-0.0038` / `+0.0615` (`+0.0653`) | `-0.182` |
| `gemma2_2b_swa` [ng] | `+11.14` | `+6.65` | `+2.16` | `+6.25` | `+0.96` | `-1.44` | `+0.00` | **`-8.97`** | **`-10.18`** | `+0.0061` / `+0.3248` (`+0.3188`) | `-0.154` |
| `starcoder2_3b_swa` [ng] | `+9.79` | `+6.46` | `+0.62` | `+6.04` | `+7.85` | `+0.00` | `+0.00` | **`-9.17`** | **`-1.94`** | `-0.0195` / `+0.2932` (`+0.3127`) | `-0.174` |

*Notes: `[ng]` marks the `7` rows excluded from primary `Holm(3)` (`5` primary models failing the strict `>=24/32` 4-cell gate [`4` passing relaxed `>=60%` mean + `1` failing both; `16 - 5 = 11` gated primary lineages] + `2` finite `SWA` controls). Shard-level query verification across `3,360` archived `inside_rec` queries (`18` `EN×RU` + `17` `EN×ZH` panels × `96` queries) confirms $d_{\text{val}} \in \{100, 140, 180\} \subset (64, 249)$, `retain ≡ 100.0%` across all `11` policies, `Hamming_window(W=64) == 0`, `streaming_502` `mid_evict` `D_retain ≡ 0.00 pp` (`max |err| = 0.0e+00`), and `max |2×2 identity err| = 2.665e-15`.*

### Table 4. Primary Confirmatory `EN × RU` `Holm(3)` Family (`4`-Cell Gated `>=24/32`, `G=11` Lineages, Two-Sided Exact `2^G` Paired Sign-Flip on `|mean(s·ΔD)|`)

> **Scorer-Heterogeneity Caveat for `H3` (`inside_rec` `D_KL`):** Unlike `H1/H2` (`0/11/0` unanimous negative across every scorer stratum, surviving `drop_eager_h1` at `G=8` and `drop_nemotron4_4b` at `G=10`), `3/11` `H3` lineage values — including the single largest positive outlier `deepseek_7b = +2.3304` nats — come from `eager_h1` (`T=72` probe validated, full `T=1536` `D_KL` drift unmeasured), `2/11` from certified `hook` (`8`-prompt audit-sample max `|ΔD_KL| = 1.07e-02` nats on `h2o/snapkv`; audit-sample maxima, not formal bounds on `96`-query `inside_rec` `H3` differences), and `1/11` from `nemotron4_4b` (`8`-prompt audit-sample max `|ΔD_KL| = 7.31e-03` nats on `h2o/snapkv`, `3.76e-02` on `h2o_w32`). `H3` (`p_Holm = 0.190430`, **FAIL TO REJECT**) is therefore strictly inconclusive.

| Hypothesis (`EN × RU` 4-Cell Gated `>=24/32`, Exact `2^G` Paired Sign-Flip) | `G` | Tier (`G_shape`) | Mean `ΔD` (`ΔDiD = 2·ΔD`) | Median `ΔD` | `pos/neg/tie` | `p_raw` | `p_Holm(3)` | `p_Bonf(3)` | Wilcoxon `p_2s` (`W+`/`W-`/`W_stat`) | Descriptive `10k BCa 95% CI`† | Decision (`α=0.05`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `H1` `D_ret(snapkv_w32) - D_ret(h2o)` (`mid_evict`, retention frac; `1.00 = 100 pp`) | 11 | `CONFIRMATORY_GE8` (`G_shape=9`) | `-0.207498` (`-0.414996`) | `-0.201389` | 0/11/0 | `0.000977` | **`0.002930`** | `0.002930` | `0.000977` (`0/66/0`) | `[-0.23483, -0.18178]` | **REJECT H0** |
| `H2` `D_ret(keyl2_min) - D_ret(h2o)`‡ (`mid_evict`, retention frac; `1.00 = 100 pp`) | 11 | `CONFIRMATORY_GE8` (`G_shape=9`) | `-0.140713` (`-0.281426`) | `-0.148611` | 0/11/0 | `0.000977` | **`0.002930`** | `0.002930` | `0.000977` (`0/66/0`) | `[-0.15933, -0.11811]` | **REJECT H0** |
| `H3` `D_KL(snapkv_w32) - D_KL(h2o)` (`inside_rec`, nats) | 11 | `CONFIRMATORY_GE8` (`G_shape=9`) | `+0.281951` (`+0.563901`) | `+0.078567` | 8/3/0 | `0.190430` | **`0.190430`** | `0.571289` | `0.147461` (`50/16/16`) | `[+0.01646, +0.97381]` | **FAIL TO REJECT** |

*†`Mean ΔD` is the prespecified lineage-mean policy contrast on $D_Y$; `ΔDiD = 2·ΔD` is `2×` the tested `ΔD`, and `W_stat = min(W+, W-)`. **‡Sign note on `H2`:** `keyl2_min_502` itself yields a **positive** script-switch retention crossover `D_ret(keyl2_min_502) = +8.38 pp` (`p_perm = 9.77e-04`, keeping lowest-$L_2$-norm keys per Devoto et al. 2024); `H2 = +8.38 - (+22.45) = -14.07 pp` is negative because `keyl2_min_502` attenuates the script-switch retention boost relative to `H2O_502`, not because `keyl2_min_502` has negative `D_ret`. `p_raw` is the exact `2^G` (`2^11 = 2,048`) **paired sign-flip permutation test on magnitudes** (`|mean(s·ΔD)| >= |mean(ΔD)|`); for tied smallest `p_raw = 2/2048 = 0.000977` (`H1, H2`), step-down `Holm(3)` multiplies by `3` (`p_Holm(3) = 3 × p_raw = 0.002930`), while largest `H3` has multiplier `1`. `FAIL TO REJECT` on `H3` does **not** establish equivalence (`TOST` not prespecified). Valid sign-flip inference relies on null sign-exchangeability/symmetry across the evaluated checkpoint panel (`G_shape=9` clusters `mistral_7b, nemotron4_4b, phi4_mini`; shared web pretraining corpora remain a limitation). Descriptive companions (`10k BCa` bootstrap, Efron 1987; exact Wilcoxon signed-rank, Wilcoxon 1945) carry zero inferential weight: on `H3`, `deepseek_7b = +2.3304` nats vs median `+0.078567` nats pulls the `n=11` bootstrap mean CI above zero, whereas exact sign-flip (`p_Holm = 0.190430`) and exploratory single-fold LOLO (`drop deepseek_7b -> mean +0.0771, unadjusted p = 0.3809`; `drop stablelm3_3b -> mean +0.3613, unadjusted single-fold p = 0.0195`, post-hoc extreme across `11` folds) confirm `H3` is unresolved at `G=11`.*

---

## 4. Ordered Telescoping Decomposition, Multi-Window Sweep, Sensitivity Strata & `EN × ZH` Corroboration (Outside `Holm(3)`)

### Table 5a. Complete `11`-Policy Family (`7` Live-Decoded + `4` Zero-Decode Window Sweeps) on Gated `EN × RU` (`G=11`)

| Policy (`K=502`, `S=4, R=249, A=249` except `Stream`) | Live? | Mean `D_ret` (pp, `p_perm`) | `Δ_EN` / `Δ_RU` (pp) | `Jaccard` vs `H2O` (`K=502` / `A=249`) | `mid_evict` Mean `D_KL` (nats, `p_perm`) | `inside_rec` Mean `D_KL` (nats, `p_perm`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`h2o_502`** | `YES` | `+22.45` (`9.77e-04`) | `+29.2` / `+15.7` | `1.000` / `1.000` | `-0.4252` (`0.0957`) | `+0.1803` (`0.1748`) |
| **`h2o_w64_502`** | `NO` | `+17.50` (`9.77e-04`) | `+20.6` / `+14.4` | `0.567` / `0.288` | zero-decode | zero-decode |
| **`snapkv_w64_502`** | `NO` | `+1.85` (`0.0068`) | `+3.3` / `+0.4` | `0.480` / `0.173` | zero-decode | zero-decode |
| **`h2o_w32_502`** | `YES` | `+17.13` (`9.77e-04`) | `+19.7` / `+14.6` | `0.561` / `0.280` | `+0.1344` (`0.6211`) | `+0.2552` (`0.1260`) |
| **`snapkv_w32_502`** | `YES` | `+1.70` (`0.0020`) | `+3.0` / `+0.4` | `0.478` / `0.170` | `+0.7278` (`0.0225`) | `+0.4623` (`0.1562`) |
| **`h2o_w8_502`** | `NO` | `+13.82` (`9.77e-04`) | `+15.7` / `+11.9` | `0.549` / `0.263` | zero-decode | zero-decode |
| **`snapkv_w8_502`** | `NO` | `+0.99` (`0.0107`) | `+2.4` / `-0.4` | `0.475` / `0.167` | zero-decode | zero-decode |
| **`tova_502`** | `YES` | `+11.31` (`9.77e-04`) | `+13.9` / `+8.7` | `0.537` / `0.248` | `+0.6061` (`0.0098`) | `+0.2685` (`0.0625`) |
| **`keyl2_min_502`** | `YES` | `+8.38` (`9.77e-04`) | `+7.7` / `+9.1` | `0.626` / `0.370` | `+0.0722` (`0.9512`) | `+0.2256` (`0.5371`) |
| **`keyl2_max_502`** | `YES` | `-0.12` (`0.7598`) | `+0.1` / `-0.4` | `0.352` / `0.018` | `+4.1509` (`9.77e-04`) | `+0.9745` (`0.0020`) |
| **`streaming_502`** | `YES` | `+0.00` (`1.0000`) | `+0.0` / `+0.0` | `0.357` / `0.022` | `+4.2458` (`9.77e-04`) | `+1.1167` (`0.0049`) |

*Ordered path telescoping & exploratory diagnostics (`EN × RU`, **`G=11` primary gated lineages** [for comparison, across all `16` finite primary lineages `H2O_502` mean `D_ret = +19.69 pp`], outside primary `Holm(3)`; displayed `2`-d.p. `pp` and `4`-d.p. `KL` values are rounded independently from unrounded `FP64` means, e.g. `-0.053270 + (-0.154228) = -0.207498` -> `-5.33 + (-15.42) = -20.75 pp` vs `17.13 - 22.45 = -5.32 pp`, and `inside_rec` `+0.074912 + (+0.207038) = +0.281951` -> `+0.0749 + (+0.2070)` vs `+0.2820` nats):*
- **`retain_mid` ordered path (`H2O -> H2O_w32 -> SnapKV_w32`):** total `SnapKV_w32 - H2O = -20.75 pp` (`p=9.77e-04`) = window step `H2O_w32 - H2O = -5.33 pp` (`p=9.77e-04`) + conditional 1D `k=5` pooling step `SnapKV_w32 - H2O_w32 = -15.42 pp` (`p=9.77e-04`). **Excluding `nemotron4_4b` (`G=10`, since `nemotron4_4b`'s `h2o_w32_502` failed `FP32`-attn `KL <= 1e-3`) yields virtually identical telescoping:** total `-21.61 pp` (`p=0.0020`) = window `-5.72 pp` (`p=0.0020`) + pooling `-15.89 pp` (`p=0.0020`). Across window sizes `W ∈ {64, 32, 8, 1 (TOVA)}`, unpooled `D_ret` declines monotonically (`+17.50, +17.13, +13.82, +11.31 pp`), whereas `k=5` neighbor pooling reduces `D_ret` to `+1.85, +1.70, +0.99 pp`, **consistent with** `5`-token local averaging smoothing isolated single-token script-switch score peaks across neighboring in-script ledger tokens.
- **`kl_mid` ordered path:** total `+1.1530` = window `+0.5596` (`p=0.0957`) + pooling `+0.5935` (`p=0.0186`) nats.
- **`kl_inside_rec` ordered path:** total `+0.2820` = window `+0.0749` + pooling `+0.2070` nats.
- **Key-L2 norm telemetry (`mid_evict`, `G=11`):** `D_key_l2_val_z = -0.2175` (`p=9.77e-04`), `D_key_l2_val_raw = -0.3890`; Spearman `ρ(D_key_l2_val_z, D_ret(keyl2_min)) = -0.391` (descriptive `ρ(D_ret(h2o), H1) = -0.964` is algebraically coupled because `H1 = D_ret(snapkv_w32) - D_ret(h2o)` contains `-D_ret(h2o)`).
- **Exploratory pairwise & between-placement contrasts:** `TOVA - H2O` `D_ret = -11.14 pp` (`p=9.77e-04`); `KeyL2_max - KeyL2_min` `D_ret = -8.50 pp` (`p=9.77e-04`); `SnapKV - Stream` `D_KL_mid = -3.5179` vs `H2O - Stream` `-4.6709` nats; **exploratory between-placement contrast** (`mid_evict minus inside_rec` `D_KL`, noting that target placement also shifts positional offset and local filler context rather than isolating pure causal mediation) = `-0.6055` (`H2O`) vs `+0.2656` (`SnapKV_w32`) nats.

### Table 5b. Exploratory Sensitivity Strata (**Within-Stratum `Holm(3)`**, `EN × RU`, Outside Primary `Holm(3)`)

| Exploratory Stratum (`EN × RU`, Outside Primary `Holm(3)`) | `G` (`Tier`) | `H1` Mean (`p_Holm`, Decision) | `H2` Mean (`p_Holm`, Decision) | `H3` Mean (`p_Holm`, Decision) |
| :--- | :---: | :---: | :---: | :---: |
| `all_finite_primary` | `16` (`CONF>=8`) | `-0.18101` (`9.16e-05`, `REJ`) | `-0.12010` (`1.22e-04`, `REJ`) | `+0.18288` (`0.2889`, `NO-REJ`) |
| `relaxed_mean60_primary` | `15` (`CONF>=8`) | `-0.18512` (`1.83e-04`, `REJ`) | `-0.12836` (`1.83e-04`, `REJ`) | `+0.22019` (`0.1633`, `NO-REJ`) |
| `drop_alibi_bloomz` | `10` (`CONF>=8`) | `-0.20811` (`0.0059`, `REJ`) | `-0.13992` (`0.0059`, `REJ`) | `+0.26364` (`0.3496`, `NO-REJ`) |
| `drop_shape_8x128x32` | `8` (`CONF>=8`) | `-0.21182` (`0.0234`, `REJ`) | `-0.14416` (`0.0234`, `REJ`) | `+0.39471` (`0.1641`, `NO-REJ`) |
| `collapse_identical_shapes` | `9` (`CONF>=8`) | `-0.21006` (`0.0117`, `REJ`) | `-0.14276` (`0.0117`, `REJ`) | `+0.34877` (`0.1719`, `NO-REJ`) |
| `drop_nemotron4_4b` | `10` (`CONF>=8`) | `-0.21607` (`0.0059`, `REJ`) | `-0.14587` (`0.0059`, `REJ`) | `+0.32228` (`0.1504`, `NO-REJ`) |
| `drop_eager_h1_audited_3_models` | `8` (`CONF>=8`) | `-0.19879` (`0.0234`, `REJ`) | `-0.12813` (`0.0234`, `REJ`) | `+0.08878` (`0.4219`, `NO-REJ`) |
| `only_all4_hook_certified_primary` | `2` (`DESC<8`) | `-0.21300` (`1.0000`, `DESC[rej=False]`) | `-0.14625` (`1.0000`, `DESC[rej=False]`) | `+0.26733` (`1.0000`, `DESC[rej=False]`) |
| `only_unmodified_eager_fallback_primary` | `5` (`DESC<8`) | `-0.20851` (`0.1875`, `DESC[rej=False]`) | `-0.12867` (`0.1875`, `DESC[rej=False]`) | `+0.05938` (`0.6875`, `DESC[rej=False]`) |
| `only_fallback_eager_primary` | `8` (`CONF>=8`) | `-0.21684` (`0.0234`, `REJ`) | `-0.14577` (`0.0234`, `REJ`) | `+0.33602` (`0.3203`, `NO-REJ`) |
| `drop_nemotron_and_bloomz` | `9` (`CONF>=8`) | `-0.21771` (`0.0117`, `REJ`) | `-0.14556` (`0.0117`, `REJ`) | `+0.30642` (`0.2930`, `NO-REJ`) |
| `drop_nemotron_and_eager_h1` | `7` (`DESC<8`) | `-0.20979` (`0.0469`, `DESC[rej=False]`) | `-0.13370` (`0.0469`, `DESC[rej=False]`) | `+0.11880` (`0.3281`, `DESC[rej=False]`) |

*Notes: Under prespecified governance (`_MIN_CONFIRMATORY_G = 8`), strata with `G < 8` (`DESC<8`, e.g., `drop_nemotron_and_eager_h1` at `G=7`, `only_unmodified_eager_fallback_primary` at `G=5` [`p_Holm = 0.1875`], `only_all4_hook_certified_primary` at `G=2` [`p_Holm = 1.0000`]) automatically enforce `reject_holm3 = False` (`DESC[rej=False]`). Achieving `G >= 8` confirmatory power therefore relies on pooling across at least two scorer sub-modes, while both `drop_eager_h1_audited_3_models` (`G=8`, `2` certified `hook` + `5` unmodified `eager` + `1` `nemotron4_4b`, `p_Holm=0.0234`, `REJ`) and `only_fallback_eager_primary` (`G=8`, `5` unmodified `eager` + `3` `eager_h1`, `p_Holm=0.0234`, `REJ`) confirm `H1/H2` do not hinge on any single scorer backend.*

### Table 6. Secondary `EN × ZH` Overlapping-Panel Corroboration (Outside Primary `Holm(3)`)

| Policy (`EN × ZH` Gated `G=13`, `10/13` overlap with `EN × RU`) | Mean `D_ret` (pp, `p_perm`) | `Δ_EN` / `Δ_ZH` (pp) | `mid_evict` `D_KL` (nats, `p_perm`) | `inside_rec` `D_KL` (nats, `p_perm`) |
| :--- | :---: | :---: | :---: | :---: |
| **`h2o_502`** | `+13.03` (`4.88e-04`) | `+34.5` / `-8.4` | `-0.3018` (`0.0740`) | `-0.0408` (`0.4436`) |
| **`h2o_w32_502`** | `+8.57` (`4.88e-04`) | `+21.5` / `-4.3` | `-0.1584` (`0.5496`) | `+0.0075` (`0.9131`) |
| **`snapkv_w32_502`** | `+0.59` (`0.0439`) | `+4.8` / `-3.7` | `+0.3818` (`0.1829`) | `+0.0329` (`0.7483`) |
| **`tova_502`** | `+5.28` (`0.0029`) | `+15.7` / `-5.2` | `+0.1720` (`0.4214`) | `+0.0377` (`0.5186`) |
| **`keyl2_min_502`** | `+3.54` (`9.77e-04`) | `+7.9` / `-0.9` | `+0.1285` (`0.3362`) | `+0.0626` (`0.1270`) |
| **`keyl2_max_502`** | `-0.12` (`0.5400`) | `+0.6` / `-0.8` | `+2.3518` (`7.32e-04`) | `+0.4050` (`0.0872`) |
| **`streaming_502`** | `+0.00` (`1.0000`) | `+0.0` / `+0.0` | `+2.3162` (`7.32e-04`) | `+0.4539` (`0.0886`) |

*Notes: `EN × ZH` shares `10/13` gated lineages with `EN × RU` (`10` shared + `gemma1_2b, llama32_3b, qwen3_4b`; `stablelm3_3b` is `M=3` `[inelig]` in `ZH`) and is therefore an **overlapping-panel corroboration**, not an independent sample replication. Unlike bidirectional `EN × RU` (`Δ_EN > 0` and `Δ_RU > 0` under `H2O`), `EN × ZH` exhibits directional asymmetry (`Δ_EN > 0` while `Δ_ZH < 0` across all `6` matched-budget scored policies, with `Δ_ZH = 0.0` for `streaming_502`, reflecting a static `CJK1 > Lat1` retention main effect in both contexts), so `EN × ZH` `H1=-0.12438` (`p_Holm=0.0015`) and `H2=-0.09488` (`p_Holm=0.0015`) corroborate attenuation of the net crossover `D_ret` over a forward-`EN`-driven regime (`H3=+0.07368`, `p_Holm=0.6729`, non-significant).*

---

## 5. Uniform Single-Provider `Tesla T4 (sm_75)` Provenance

### Table 7. Per-Model Build, Installed Package Count (`pip_freeze`), Tokenizer Backend, Prefill Scorer & Runtime Forward `torch.profiler` CUDA Kernels

| `family_id` | Provider / GPU | `torch` / `triton` / `tf` | Installed Pkgs (`pip_freeze` `SHA[:10]`) | `Tok Backend` | `hf_device_map` | Prefill Scorer | Runtime Forward `torch.profiler` Top Kernel (`P`, `D`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `bloomz_3b` | `colab_1xt4` / `sm_75` | `2.14.1+cu130` / `3.8.0` / `5.20.2` | 706 (`79e66dc68c`) | `AutoTokenizer(fast)` | `0` | `hook` | `eager` (in-situ) · P: `void (anonymous namespace)::softmax_warp_forward… (74760µs, n=30)` · D: `void (anonymous namespace)::softmax_warp_forward… (232µs, n=30)` |
| `danube3_4b` | `colab_1xt4` / `sm_75` | `2.14.1+cu130` / `3.8.0` / `5.20.2` | 706 (`79e66dc68c`) | `AutoTokenizer(fast)` | `0` | `eager` | `sdpa` (in-situ) · P: `fmha_cutlassF_f16_aligned_32x128_rf_sm75(PyTorch… (60902µs, n=24)` · D: `fmha_cutlassF_f16_aligned_32x128_rf_sm75(PyTorch… (1559µs, n=24)` |
| `deepseek_7b` | `colab_1xt4` / `sm_75` | `2.14.1+cu130` / `3.8.0` / `5.20.2` | 706 (`79e66dc68c`) | `tokenizers.Tokenizer(tokenizer.json)` | `0` | `eager_h1` | `sdpa` (in-situ) · P: `fmha_cutlassF_f16_aligned_32x128_rf_sm75(PyTorch… (64926µs, n=30)` · D: `fmha_cutlassF_f16_aligned_32x128_rf_sm75(PyTorch… (1835µs, n=30)` |
| `falcon3_3b` | `colab_1xt4` / `sm_75` | `2.14.1+cu130` / `3.8.0` / `5.20.2` | 706 (`79e66dc68c`) | `AutoTokenizer(fast)` | `0` | `hook` | `sdpa` (in-situ) · P: `fmha_cutlassF_f16_aligned_32x128_gmem_sm75(PyTor… (55036µs, n=22)` · D: `fmha_cutlassF_f16_aligned_32x128_gmem_sm75(PyTor… (1723µs, n=22)` |
| `gemma1_2b` | `colab_1xt4` / `sm_75` | `2.14.1+cu130` / `3.8.0` / `5.20.2` | 706 (`79e66dc68c`) | `AutoTokenizer(fast)` | `0` | `eager` | `sdpa` (in-situ) · P: `fmha_cutlassF_f16_aligned_32x128_gmem_sm75(PyTor… (28523µs, n=18)` · D: `fmha_cutlassF_f16_aligned_32x128_gmem_sm75(PyTor… (1118µs, n=18)` |
| `granite33_2b` | `colab_1xt4` / `sm_75` | `2.14.1+cu130` / `3.8.0` / `5.20.2` | 706 (`79e66dc68c`) | `AutoTokenizer(fast)` | `0` | `eager` | `sdpa` (in-situ) · P: `fmha_cutlassF_f16_aligned_64x64_rf_sm75(PyTorchM… (41404µs, n=40)` · D: `fmha_cutlassF_f16_aligned_64x64_rf_sm75(PyTorchM… (2036µs, n=40)` |
| `llama32_3b` | `colab_1xt4` / `sm_75` | `2.14.1+cu130` / `3.8.0` / `5.20.2` | 706 (`79e66dc68c`) | `AutoTokenizer(fast)` | `0` | `eager` | `sdpa` (in-situ) · P: `fmha_cutlassF_f16_aligned_32x128_rf_sm75(PyTorch… (44156µs, n=28)` · D: `fmha_cutlassF_f16_aligned_32x128_rf_sm75(PyTorch… (1441µs, n=28)` |
| `mistral_7b` | `colab_1xt4` / `sm_75` | `2.14.1+cu130` / `3.8.0` / `5.20.2` | 706 (`79e66dc68c`) | `AutoTokenizer(fast)` | `0` | `eager_h1` | `sdpa` (in-situ) · P: `fmha_cutlassF_f16_aligned_32x128_rf_sm75(PyTorch… (83501µs, n=32)` · D: `fmha_cutlassF_f16_aligned_32x128_rf_sm75(PyTorch… (2108µs, n=32)` |
| `nemotron4_4b` | `colab_1xt4` / `sm_75` | `2.14.1+cu130` / `3.8.0` / `5.20.2` | 706 (`79e66dc68c`) | `AutoTokenizer(fast)` | `0` | `hook` | `sdpa` (in-situ) · P: `fmha_cutlassF_f16_aligned_32x128_rf_sm75(PyTorch… (44696µs, n=32)` · D: `fmha_cutlassF_f16_aligned_32x128_rf_sm75(PyTorch… (1872µs, n=32)` |
| `olmo2_1b` | `colab_1xt4` / `sm_75` | `2.14.1+cu130` / `3.8.0` / `5.20.2` | 706 (`79e66dc68c`) | `AutoTokenizer(fast)` | `0` | `hook` | `sdpa` (in-situ) · P: `fmha_cutlassF_f16_aligned_32x128_rf_sm75(PyTorch… (15933µs, n=16)` · D: `fmha_cutlassF_f16_aligned_32x128_rf_sm75(PyTorch… (732µs, n=16)` |
| `phi4_mini` | `colab_1xt4` / `sm_75` | `2.14.1+cu130` / `3.8.0` / `5.20.2` | 706 (`79e66dc68c`) | `AutoTokenizer(fast)` | `0` | `hook` | `sdpa` (in-situ) · P: `fmha_cutlassF_f16_aligned_32x128_rf_sm75(PyTorch… (62121µs, n=32)` · D: `fmha_cutlassF_f16_aligned_32x128_rf_sm75(PyTorch… (1654µs, n=32)` |
| `qwen3_4b` | `colab_1xt4` / `sm_75` | `2.14.1+cu130` / `3.8.0` / `5.20.2` | 706 (`79e66dc68c`) | `AutoTokenizer(fast)` | `0` | `eager` | `sdpa` (in-situ) · P: `fmha_cutlassF_f16_aligned_32x128_rf_sm75(PyTorch… (71069µs, n=36)` · D: `fmha_cutlassF_f16_aligned_32x128_rf_sm75(PyTorch… (2071µs, n=36)` |
| `sarashina22_3b` | `colab_1xt4` / `sm_75` | `2.14.1+cu130` / `3.8.0` / `5.20.2` | 706 (`79e66dc68c`) | `SentencePieceProcessor(tokenizer.model)` | `0` | `eager` | `sdpa` (in-situ) · P: `fmha_cutlassF_f16_aligned_32x128_gmem_sm75(PyTor… (76427µs, n=32)` · D: `fmha_cutlassF_f16_aligned_32x128_gmem_sm75(PyTor… (2167µs, n=32)` |
| `smollm3_3b` | `colab_1xt4` / `sm_75` | `2.14.1+cu130` / `3.8.0` / `5.20.2` | 706 (`79e66dc68c`) | `AutoTokenizer(fast)` | `0` | `eager` | `sdpa` (in-situ) · P: `fmha_cutlassF_f16_aligned_32x128_rf_sm75(PyTorch… (45675µs, n=36)` · D: `fmha_cutlassF_f16_aligned_32x128_rf_sm75(PyTorch… (1585µs, n=36)` |
| `stablelm3_3b` | `colab_1xt4` / `sm_75` | `2.14.1+cu130` / `3.8.0` / `5.20.2` | 706 (`79e66dc68c`) | `AutoTokenizer(fast)` | `0` | `eager` | `sdpa` (in-situ) · P: `fmha_cutlassF_f16_aligned_32x128_rf_sm75(PyTorch… (55941µs, n=32)` · D: `fmha_cutlassF_f16_aligned_32x128_rf_sm75(PyTorch… (1806µs, n=32)` |
| `yi15_6b` | `colab_1xt4` / `sm_75` | `2.14.1+cu130` / `3.8.0` / `5.20.2` | 706 (`79e66dc68c`) | `AutoTokenizer(fast)` | `0` | `eager_h1` | `sdpa` (in-situ) · P: `fmha_cutlassF_f16_aligned_32x128_rf_sm75(PyTorch… (77797µs, n=32)` · D: `fmha_cutlassF_f16_aligned_32x128_rf_sm75(PyTorch… (2116µs, n=32)` |
| `gemma2_2b_swa` | `colab_1xt4` / `sm_75` | `2.14.1+cu130` / `3.8.0` / `5.20.2` | 706 (`79e66dc68c`) | `AutoTokenizer(fast)` | `0` | `eager` | `eager` (in-situ) · P: `void (anonymous namespace)::softmax_warp_forward… (16530µs, n=26)` · D: `void (anonymous namespace)::softmax_warp_forward… (110µs, n=26)` |
| `gemma3_4b_swa` | `colab_1xt4` / `sm_75` | `2.14.1+cu130` / `3.8.0` / `5.20.2` | 706 (`79e66dc68c`) | `AutoTokenizer(fast)` | `0` | N/A | `sdpa` (in-situ) · P: `fmha_cutlassF_f16_aligned_32x128_gmem_sm75(PyTor… (85497µs, n=34)` · D: `fmha_cutlassF_f16_aligned_32x128_gmem_sm75(PyTor… (2456µs, n=34)` |
| `mamba2_0kv` | `colab_1xt4` / `sm_75` | `2.14.1+cu130` / `3.8.0` / `5.20.2` | 706 (`79e66dc68c`) | `AutoTokenizer(fast)` | `0` | N/A | N/A (zero-KV SSM no-op) |
| `starcoder2_3b_swa` | `colab_1xt4` / `sm_75` | `2.14.1+cu130` / `3.8.0` / `5.20.2` | 706 (`79e66dc68c`) | `AutoTokenizer(fast)` | `0` | `hook` | `sdpa` (in-situ) · P: `fmha_cutlassF_f16_aligned_32x128_rf_sm75(PyTorch… (51169µs, n=30)` · D: `fmha_cutlassF_f16_aligned_32x128_rf_sm75(PyTorch… (1880µs, n=30)` |

*Notes: `706` is the exact installed Python package count (`len(pip_freeze)`); the full `706`-line `pip freeze` output (`SHA-256: 79e66dc68cafeb2e8208f53f66fc85341031e654e7d58799ea1f63688f3fa63e`) and per-container `nvidia-smi` UUID/driver CSV (`driver 580.82.07`) from the homogeneous Google Colab `Tesla T4` image (`torch 2.14.1+cu130`, `triton 3.8.0`, `transformers 5.20.2`) are archived verbatim in `env_provenance` inside `omri_paper20_evict_policy_empirical.json`. `Runtime Forward torch.profiler` records the model's native attention backend (`sdpa` or `eager`) used during competence gating and `K=502` suffix decoding, whereas `Prefill Scorer` records the audited `T=1536` policy-score extraction backend (`hook`, unmodified `eager`, or per-head `eager_h1`).*

---

## 6. Limitations, Scope & Threats to Validity

1. **Structured ICL Ledger, Protected Recency & Context Length (`T=1536, K=502`):** Results apply to newline-isolated single-token values inside 4-shot ledgers at `T=1536` on `FP16 Tesla T4 (sm_75)` (`uncompacted` RoPE positions, uniform per-layer budgets, shared protected set `S=4, R=249`). Observation-window policies (`W=32`) naturally weight middle tokens attended by late prefix queries, and generalization to head-wise dynamic KV allocation (`SnapKV` per-head top-k, `PyramidKV`, `Quest`), multi-token words, or `>=32K` prose is not established here.
2. **Mixed Post-Fallback Scorers, Unmeasured `T=1536` `eager_h1` `D`-Drift & `H3` Power/Skew:** Only `2/11` primary gated lineages passed `all-4` `hook` certification (`5/11` ran exact unmodified `eager`; `3/11` ran `eager_h1` whose `72`-token probe diff is `<= 8.40e-02` but whose full `T=1536` `D`-level deviation from unmodified `eager` is unmeasured on `15 GiB` T4; `1/11` ran `nemotron4_4b` `FP32 hook` with `3/4` `FP32`-attn certification and **failed `h2o_w32_502` `KL <= 1e-3`** [`|ΔD_KL| = 3.76e-02` nats]). While `H1` and `H2` survive `drop_eager_h1_audited_3_models` (`G=8`, `p_Holm=0.0234`) and `drop_nemotron4_4b` (`G=10`, `p_Holm=0.0059`), `H3` (`inside_rec` `D_KL`) is right-skewed and LOLO-fragile at `G=11` and requires larger lineage panels or prespecified equivalence (`TOST`) bounds to resolve.
3. **Bidirectional Script-Switch Contrast, Overlapping `EN × ZH` Construct Asymmetry & Governance:** Distinct vocabulary items prevent isolating visual glyph shape from higher-order `context × subword-familiarity` interactions; `EN × ZH` overlaps `10/13` lineages with `EN × RU` and exhibits `Δ_ZH < 0` across all `6` scored policies (limiting `EN × ZH` construct validity to net crossover attenuation over a forward-`EN`-driven regime rather than symmetric bidirectional switching); distinct checkpoints can share web pretraining corpora despite `G_shape=9` clustering; pre-specification is SHA-pinned locally (not OSF); and this deposit is a **self-deposited non-peer-reviewed CERN Zenodo preprint**.

---

## References

1. Zhang, Z. et al. (2023). *H2O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models.* NeurIPS 2023.
2. Li, Y. et al. (2024). *SnapKV: LLM Knows What You are Looking for Before Generation.* NeurIPS 2024.
3. Oren, M., Hassid, M., Adi, Y., & Schwartz, R. (2024). *Transformers are Multi-State RNNs (TOVA).* arXiv:2401.06104.
4. Devoto, A., Zhao, Y., Scardapane, S., & Minervini, P. (2024). *A Simple and Effective $L_2$ Norm-Based Strategy for KV Cache Compression.* EMNLP 2024 (`arXiv:2406.11430`; establishes low key $L_2$ norm $\Rightarrow$ high attention score, retaining lowest-$L_2$-norm keys).
5. Xiao, G. et al. (2024). *Efficient Streaming Language Models with Attention Sinks.* ICLR 2024.
6. Mantush, M. (2026). *OMRI Preprint #19 (`OMRI-SCRIPT-SALIENT-2X2`).* CERN Zenodo (`10.5281/zenodo.25618457`).
7. Efron, B. (1987). *Better Bootstrap Confidence Intervals.* Journal of the American Statistical Association, 82(397), 171–185.
8. Wilcoxon, F. (1945). *Individual Comparisons by Ranking Methods.* Biometrics Bulletin, 1(6), 80–83.

---

## Appendix A. Leave-One-Lineage-Out (`LOLO`) Robustness (`EN × RU` Primary `Holm(3)`, Exploratory)

| Hypothesis | Dropped `family_id` | `G-1` | Mean | `p_raw` | `p_Holm(3)` | `p_Bonf(3)` | Tier |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `H1` | `bloomz_3b` | 10 | `-0.208109` | `0.001953` | `0.005859` | `0.005859` | `CONFIRMATORY_GE8` |
| `H1` | `danube3_4b` | 10 | `-0.198300` | `0.001953` | `0.005859` | `0.005859` | `CONFIRMATORY_GE8` |
| `H1` | `deepseek_7b` | 10 | `-0.203040` | `0.001953` | `0.005859` | `0.005859` | `CONFIRMATORY_GE8` |
| `H1` | `granite33_2b` | 10 | `-0.207883` | `0.001953` | `0.005859` | `0.005859` | `CONFIRMATORY_GE8` |
| `H1` | `mistral_7b` | 10 | `-0.204094` | `0.001953` | `0.005859` | `0.005859` | `CONFIRMATORY_GE8` |
| `H1` | `nemotron4_4b` | 10 | `-0.216073` | `0.001953` | `0.005859` | `0.005859` | `CONFIRMATORY_GE8` |
| `H1` | `phi4_mini` | 10 | `-0.205787` | `0.001953` | `0.005859` | `0.005859` | `CONFIRMATORY_GE8` |
| `H1` | `sarashina22_3b` | 10 | `-0.210670` | `0.001953` | `0.005859` | `0.005859` | `CONFIRMATORY_GE8` |
| `H1` | `smollm3_3b` | 10 | `-0.209787` | `0.001953` | `0.005859` | `0.005859` | `CONFIRMATORY_GE8` |
| `H1` | `stablelm3_3b` | 10 | `-0.210344` | `0.001953` | `0.005859` | `0.005859` | `CONFIRMATORY_GE8` |
| `H1` | `yi15_6b` | 10 | `-0.208391` | `0.001953` | `0.005859` | `0.005859` | `CONFIRMATORY_GE8` |
| `H2` | `bloomz_3b` | 10 | `-0.139923` | `0.001953` | `0.005859` | `0.005859` | `CONFIRMATORY_GE8` |
| `H2` | `danube3_4b` | 10 | `-0.138725` | `0.001953` | `0.005859` | `0.005859` | `CONFIRMATORY_GE8` |
| `H2` | `deepseek_7b` | 10 | `-0.134993` | `0.001953` | `0.005859` | `0.005859` | `CONFIRMATORY_GE8` |
| `H2` | `granite33_2b` | 10 | `-0.143066` | `0.001953` | `0.005859` | `0.005859` | `CONFIRMATORY_GE8` |
| `H2` | `mistral_7b` | 10 | `-0.138639` | `0.001953` | `0.005859` | `0.005859` | `CONFIRMATORY_GE8` |
| `H2` | `nemotron4_4b` | 10 | `-0.145865` | `0.001953` | `0.005859` | `0.005859` | `CONFIRMATORY_GE8` |
| `H2` | `phi4_mini` | 10 | `-0.140396` | `0.001953` | `0.005859` | `0.005859` | `CONFIRMATORY_GE8` |
| `H2` | `sarashina22_3b` | 10 | `-0.147102` | `0.001953` | `0.005859` | `0.005859` | `CONFIRMATORY_GE8` |
| `H2` | `smollm3_3b` | 10 | `-0.137886` | `0.001953` | `0.005859` | `0.005859` | `CONFIRMATORY_GE8` |
| `H2` | `stablelm3_3b` | 10 | `-0.142805` | `0.001953` | `0.005859` | `0.005859` | `CONFIRMATORY_GE8` |
| `H2` | `yi15_6b` | 10 | `-0.138443` | `0.001953` | `0.005859` | `0.005859` | `CONFIRMATORY_GE8` |
| `H3` | `bloomz_3b` | 10 | `+0.263642` | `0.349609` | `0.349609` | `1.000000` | `CONFIRMATORY_GE8` |
| `H3` | `danube3_4b` | 10 | `+0.274103` | `0.291016` | `0.291016` | `0.873047` | `CONFIRMATORY_GE8` |
| `H3` | `deepseek_7b` | 10 | `+0.077101` | `0.380859` | `0.380859` | `1.000000` | `CONFIRMATORY_GE8` |
| `H3` | `granite33_2b` | 10 | `+0.302289` | `0.214844` | `0.214844` | `0.644531` | `CONFIRMATORY_GE8` |
| `H3` | `mistral_7b` | 10 | `+0.310597` | `0.189453` | `0.189453` | `0.568359` | `CONFIRMATORY_GE8` |
| `H3` | `nemotron4_4b` | 10 | `+0.322281` | `0.150391` | `0.150391` | `0.451172` | `CONFIRMATORY_GE8` |
| `H3` | `phi4_mini` | 10 | `+0.303184` | `0.212891` | `0.212891` | `0.638672` | `CONFIRMATORY_GE8` |
| `H3` | `sarashina22_3b` | 10 | `+0.292265` | `0.250000` | `0.250000` | `0.750000` | `CONFIRMATORY_GE8` |
| `H3` | `smollm3_3b` | 10 | `+0.291039` | `0.250000` | `0.250000` | `0.750000` | `CONFIRMATORY_GE8` |
| `H3` | `stablelm3_3b` | 10 | `+0.361342` | `0.019531` | `0.019531` | `0.058594` | `CONFIRMATORY_GE8` |
| `H3` | `yi15_6b` | 10 | `+0.303616` | `0.210938` | `0.210938` | `0.632812` | `CONFIRMATORY_GE8` |

## Appendix B. Rounded Gated Lineage Vectors (`6 d.p.`, `family_id`-Sorted)

| `family_id` | `EN×RU` `H1` | `EN×RU` `H2` | `EN×RU` `H3` | `EN×ZH` `H1` | `EN×ZH` `H2` | `EN×ZH` `H3` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `bloomz_3b` | `-0.201389` | `-0.148611` | `+0.465037` | `-0.075694` | `-0.082639` | `+0.110553` |
| `danube3_4b` | `-0.299479` | `-0.160590` | `+0.360432` | `-0.220486` | `-0.129340` | `+0.163198` |
| `deepseek_7b` | `-0.252083` | `-0.197917` | `+2.330448` | `-0.072222` | `-0.051389` | `-0.130441` |
| `gemma1_2b` | — | — | — | `+0.005787` | `+0.030093` | `+0.065934` |
| `granite33_2b` | `-0.203646` | `-0.117187` | `+0.078567` | `-0.228125` | `-0.186979` | `-0.073521` |
| `llama32_3b` | — | — | — | `-0.269345` | `-0.226190` | `-0.442004` |
| `mistral_7b` | `-0.241536` | `-0.161458` | `-0.004516` | `-0.119792` | `-0.057943` | `-0.010860` |
| `nemotron4_4b` | `-0.121745` | `-0.089193` | `-0.121349` | `-0.092448` | `-0.098958` | `+0.112912` |
| `phi4_mini` | `-0.224609` | `-0.143880` | `+0.069619` | `-0.129557` | `-0.079427` | `+0.034836` |
| `qwen3_4b` | — | — | — | `-0.076968` | `-0.047454` | `+1.277946` |
| `sarashina22_3b` | `-0.175781` | `-0.076823` | `+0.178811` | `-0.115885` | `-0.082682` | `+0.224990` |
| `smollm3_3b` | `-0.184606` | `-0.168981` | `+0.191072` | `-0.133681` | `-0.137153` | `-0.349926` |
| `stablelm3_3b` | `-0.179036` | `-0.119792` | `-0.511958` | — | — | — |
| `yi15_6b` | `-0.198568` | `-0.163411` | `+0.065295` | `-0.088542` | `-0.083333` | `-0.025730` |

---

*Released with `OMRI v1.2.6` (`Apache-2.0` software, `CC-BY-4.0` paper/data; Preprint #20).*

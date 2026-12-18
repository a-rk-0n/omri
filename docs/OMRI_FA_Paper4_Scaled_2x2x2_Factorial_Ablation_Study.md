# OMRI-FA (`Open LLM Factorial Architecture MRI`, `v1.0.6` Preprint #4): Two-Tier Orthogonal $2^3$ Yates Factorial Tomography and Zero-Parameter-Discrepancy `Sparse MoE` vs `Dense` Probe (`21M–25M` Reference Cube and `0.52B–0.84B` Early Pre-Training Probe)

**Authors:** Mike Mantush (ORCID: `0009-0004-8539-6661`), Arkon Research  
**Publication Status:** Self-deposited scientific preprint (`Apache-2.0` code, `CC-BY-4.0` manuscript & empirical datasets; not yet peer-reviewed by an external journal or conference)  
**Companion Open-Source Instruments (`PyPI`: `omri==1.0.6` / `open-llm-mri==1.0.6`, CERN Zenodo Software DOI: `10.5281/zenodo.25330409`):**  
- `omri/instruments/factorial_anova.py` (`OMRI-FA`: orthogonal $2^3$ Yates contrast decomposition, exact Parseval cell-mean sum-of-squares verification, closed-form Abramowitz–Stegun Student-$t$ tail evaluation, exact $2^S$ paired sign-flip permutation inference via `omri/core/stats.py`, step-down Holm–Bonferroni FWER control on unrounded $p$-values, and zero-parameter-discrepancy `Sparse MoE` vs `Dense` parameter-count decomposition)  
- `scripts/169_run_scaled_2x2x2_factorial_ablation_ladder.py` (`NVIDIA Tesla T4` `sm_75` atomic single-seed GPU runner; worker script SHA-256: `63d91eca8e0e3055978e1c59f164e4baf9589f12632eb93afd53bb4510e78589`)  
- `tests/test_omri_v1_0_6.py` (`test_08_yates_2x2x2_factorial_anova_and_capacity_matching`, `8/8` unit tests passing)  
**Archived Empirical Dataset (`130` Total Runs Across `21.4M–24.6M` and `522.8M–837.7M` Parameter Tiers on `NVIDIA Tesla T4`):**  
- `results/sprint3_live/omri_paper4_factorial_2x2x2_scaled_0p84b_report.json` (SHA-256: `0e06f86bb4bfe243b791f802032dfdeb507648cc4246d6f56fee9a8119aeecd6`; corpus & tokenizer: `RWKV-World` `V = 65,536` trie tokenizer across four interleaved domains `en_edu`, `ru_wiki`, `code_py`, and `math` from `duel_shards_v1@b7e71ee8`)

---

## Abstract

In Preprint #1 (`OMRI` Levels `1–5`, DOI: `10.5281/zenodo.25321036`), a `72`-run (`12 arms × 6 seeds`) ablation study on `DPLR` matrix-recurrent (`RWKV-7`) backbones at reference scale (`L = 6, D = 256, T = 256`, `21.4M–24.6M` total / `4.57M–7.81M` non-embedding parameters, `420` steps = `1.72M` tokens/run) identified identity-initialized `4`-tap causal `Conv1D(k=4)` (replacing the baseline `2`-tap boxcar FFN token-shift $0.5(h_t + h_{t-1})$) and `C2` (`1`-shared + `Top-2/6` routed) `Sparse MoE` as primary cross-entropy reducers, but left open four experimental design questions: (i) missing pairwise cube vertices `(1, 1, 0)`, `(1, 0, 1)`, and `(0, 1, 1)` required to close the orthogonal $2^3$ Yates cube; (ii) whether `Conv1D(k=4)` requires `A1–A4` state modifications (`A0 + Conv1D` control); (iii) a **zero-parameter-discrepancy (`0`-scalar-diff) trainable-parameter-matched `Dense` control** separating total trainable FFN parameter count from architectural sparsity and early-optimization dynamics; and (iv) an independent **same-batch `0.52B–0.84B` early pre-training $2^3$ probe** (`T = 1024`, where Factor A and Factor C match Tier 1's structural rules while Factor B tests `Pyramid 64²→128²→256²` state geometry instead of Tier 1's `Q14.18 QAT`).

We introduce **`OMRI-FA`** (`omri.instruments.factorial_anova`) and execute **58 new from-scratch `NVIDIA Tesla T4` runs**: `31` Tier-1 runs completing a **`102`-run (`17 × 6` seeds) reference ledger** (`+1` cross-session `A4` canary), and **`27` same-batch Tier-2 runs (`9 × 3` paired seeds) at `0.52B–0.84B` scale** (**`522,849,280`–`837,729,280` total / `438.96M`–`753.84M` non-embedding parameters**, `≈96×` within-class non-embedding jump, `L = 24, D = 1280, V = 65,536` tied, primary horizon `T = 1024`, `160` steps $\times$ `4 × 1024` tokens = `655,360` tokens/run, `CE ≈ 7.33–8.09` nats), establishing four results:

1. **Tier-1 `48`-Run Yates $2^3$ Cube and Batch-Clean Corner Additivity (`R_int = +0.0063` nats, $p_t = 0.6951$):** Across `S = 6` paired seeds (`48` runs on `A4`: `Conv1D(k=4)` $\times$ `Q14.18 QAT` $\times$ `C2 Sparse MoE`), unrounded main effects account for **`99.84%` of descriptive cell-mean sum-of-squares** (`Conv1D(k=4)`: $-0.2269$ nats, $p_{\text{Holm}(7)} = 1.46\times 10^{-5}$, exact $2^6$ sign-flip $p = 0.03125$, `93.76%` of $\mathrm{SS}$; `Sparse MoE`: $-0.0578$ nats, $p_{\text{Holm}(7)} = 0.00195$, sign-flip $p = 0.03125$, `6.09%` of $\mathrm{SS}$; `Q14.18 QAT`: $+0.0002$ nats, `95% CI` $[-0.0066, +0.0071]$ — statistically equivalent within $\pm 0.0071$ nats, `0.00%` of $\mathrm{SS}$), while the four interaction contrasts sum to **`0.16%` of descriptive $\mathrm{SS}$** (all $p_{\text{Holm}(7)} = 1.000$). Because vertices `110, 101, 011` were trained in a later session than archived vertices (`|Δ_canary| = 0.0163` nats on `1` `A4` seed, capable of shifting $E_{ABC}$ by $-3\delta/4 \approx -0.012$ nats), individual Tier-1 Yates interactions are bounded by cross-batch uncertainty, whereas the **corner residual $R_{\text{int}} = Y_{111} - Y_{100} - Y_{010} - Y_{001} + 2 Y_{000} = +0.00626$ nats ($t_5 = 0.42$, unadjusted $p_t = 0.6951$) uses exclusively same-session archived vertices and provides a batch-clean test of 3-factor additivity**.
2. **Standalone `A0 + Conv1D(k=4)` Requires No `A1–A4` State Modifications:** Adding identity-initialized `Conv1D(k=4)` to vanilla uniform-`64²` `RWKV-7` (`A0_plus_conv1d_only`, `4.58M` non-emb params, `0` pyramid/`SO(8)`/liquid-`dt` modules) yields `6`-seed mean **`CE = 5.9807`** ($\Delta = -0.2593$ nats vs `A0`, $t_5 = -29.83$, $p_t = 7.94\times 10^{-7}$), an effect not smaller within CI than on `A4` ($-0.2318$ nats to `5.9818`; difference $+0.0275$ nats, `95% CI` $[-0.0021, +0.0571]$, $p_t = 0.0628$, subject to cross-session drift $\le 0.016$ nats).
3. **Same-Batch `0.52B–0.84B` Early Pre-Training Yates $2^3$ Probe (`T = 1024` Primary, `S = 3`, `0` Cross-Batch Drift):** At `0.52B–0.84B` (`160` steps = `655,360` tokens/run = `7.82\times 10^{-4}` tok/param; exact sign-flip floor $p_{\min} = 2/2^3 = 0.25$ at $S = 3$; inference parametric via paired Gaussian Student-$t_2$), replacing the `2`-tap boxcar FFN shift $0.5(h_t + h_{t-1})$ with an identity-initialized ($\delta_0 = [0,0,0,1]$) `4`-tap causal FIR filter (`Factor A`) yields **`E_A = -0.4055` nats** (`95% CI` $[-0.4670, -0.3439]$, $t_2 = -28.34$, $p_t = 0.00124$, $p_{\text{Holm}(7)} = 0.00870$, `58.38%` of descriptive $\mathrm{SS}$). Off-identity tap energy ($\in [2.6\times 10^{-5}, 4.0\times 10^{-5}]$) confirms that in this `160`-step regime, `Factor A` acts by eliminating the `2`-tap boxcar high-frequency attenuation (`-3 dB` at $f_s/4$ and a spectral null at Nyquist $\omega = \pi$). `C2 Sparse MoE` (`Factor C`) yields **`E_C = -0.3414` nats** (`95% CI` $[-0.4976, -0.1852]$, $t_2 = -9.40$, nominal $p_t = 0.01112$, $p_{\text{Holm}(7)} = 0.06672$, `41.39%` of $\mathrm{SS}$), `Pyramid 64²→128²→256²` (`Factor B`) shows no detectable benefit ($+0.0182$ nats, $p_t = 0.1671$, `0.12%` of $\mathrm{SS}$), and individual Yates interactions sum to **`0.11%` of quadratic $\mathrm{SS}$** (all $p_{\text{Holm}(7)} \ge 0.457$), while the unadjusted corner contrast $R_{\text{int}} = +0.0442$ nats ($t_2 = 5.80$, nominal $p_t = 0.0285$) reflects a modest `5.7%` sub-additive overlap relative to the `-0.777`-nat linear sum.
4. **Exact Zero-Parameter-Discrepancy (`0`-Scalar-Diff) `Sparse MoE` vs `Dense` Audit:** Setting bias-free `Dense` width to $d_{\text{ff}}^{\star} = d_{\text{sh}} + 6 d_{\text{exp}} + 3$ achieves **exact trainable-parameter equality**: `d_ff = 1923` (`24,583,040 == 24,583,040` total / `7,805,824` non-emb params in Tier 1, where `A5c` activates **`4,660,096` non-emb [`-40.30%`] and `21,437,312` total [`-12.80%`] params/token**) and `d_ff = 9603` (**`837,729,280 == 837,729,280` total / `753,843,200` non-emb params in Tier 2**, where `S111` activates **`439,270,400` non-emb [`-41.73%`] and `523,156,480` total [`-37.55%`] params/token**). At matched trainable parameters, the **early-training optimization-speed advantage of `Sparse MoE` over `0`-diff `Dense`** is `-0.0268` nats in Tier 1 (nominal $p_t = 0.0300$, `Holm(3)` $p = 0.0600$, sign-flip $p = 0.0625$, bounded by the `0.0163`-nat cross-batch caveat) and **`-0.1716` nats in same-batch Tier 2** (`50.8%` of apparent MoE gain, `95% CI` $[-0.2203, -0.1229]$, $t_2 = -15.16$, nominal $p_t = 0.00432$, **`Holm(3)` $p = 0.01023$** — and **$p_{\text{Holm}(10)} = 0.03025 < 0.05$ under joint `10`-test sensitivity pooling** — exact sign-flip floor $0.25$ at $S = 3$; inference parametric) within the early `655K`-token multi-domain regime.

---

## 0. Experimental Design Audit & Methodological Hygiene Ledger

| Design Question from Preprint #1 | Potential Confound / Statistical Pitfall | Resolution in `OMRI-FA` (`130` Total Runs) | Empirical Result & Honest Caveat |
|:---------------------------------|:-----------------------------------------|:-------------------------------------------|:---------------------------------|
| **1. Missing Pairwise Vertices (`110, 101, 011`) & Cross-Batch Algebra** | In Tier 1, adding new `110, 101, 011` to archived vertices means a session offset $+\delta$ shifts $E_{ABC}$ by $-3\delta/4$ and $E_{AB,AC,BC}$ by $-\delta/4$. | Report both Tier-1 Yates effects (with explicit $-3\delta/4$ batch-sensitivity bound from `|Δ_canary| = 0.0163` nats) **and** batch-clean $R_{\text{int}}$ + a `100%` **same-batch** `24`-run cube at `0.52B–0.84B`. | Tier-1 batch-clean $R_{\text{int}} = +0.0063$ nats ($p_t = 0.6951$); same-batch Tier-2 interaction $\mathrm{SS}$ is `0.11%` ($R_{\text{int}} = +0.0442$ nats, `5.7%` sub-additivity). |
| **2. Two-Tier Factor Mapping (`A, B, C`)** | Factor B tests `Q14.18 QAT` in Tier 1 vs `Pyramid 64→128→256` in Tier 2; treating both cubes as an identical 3-factor scale ladder would overclaim. | Frame explicitly as a **two-tier probe**: both tiers share identical $\delta_0$-initialized `4`-tap FIR vs `2`-tap boxcar (`Factor A`) and `C2 Top-2/6 MoE` (`Factor C`), while `Factor B` tests distinct zero-gain hypotheses. | JSON factor renamed `FIR4_identity_init_vs_boxcar2`; cross-tier structural comparison restricted strictly to `Factor A` and `Factor C`. |
| **3. Active vs Total Parameter Parity in `Sparse MoE`** | Active-matched `Dense` ignores inactive experts; inconsistent `%` bases (`non-emb` vs `total`) distort active-compute savings. | Exact $d_{\text{ff}}^{\star} = d_{\text{sh}} + 6 d_{\text{exp}} + 3$ (`1923` & `9603`, `0` scalar diff) and **dual active-parameter reporting on both non-emb and total bases**. | Active savings: **`-40.30%` non-emb / `-12.80%` total** (`4,660,096` / `21,437,312`) in Tier 1; **`-41.73%` non-emb / `-37.55%` total** (`439,270,400` / `523,156,480`) in Tier 2. |
| **4. Multiplicity Families, $S=3$ Power & Early Optimization Dynamics** | At $S=3$, sign-flip $p_{\min}=0.25$; at `655K` tokens (`MI ≈ 0.01–0.02` bits), `MoE - Dense9603` reflects optimization conditioning rather than saturated capacity. | Primary endpoint `T = 1024` (with `T = 256` & `Late - Early` secondary), joint **`Holm(10)` sensitivity check**, and explicit early-optimization attribution (`§4`). | `S111 - S11D = -0.1716` nats survives both `Holm(3)` ($p = 0.01023$) and joint `Holm(10)` ($p = 0.03025$). |

---

## 1. Mathematical Formulation of `OMRI-FA` (`omri/instruments/factorial_anova.py`)

### 1.1 Orthogonal Yates $2^3$ Contrast Algebra, Parseval Identity, and Corner Residual Identity

For binary factors $(a, b, c) \in \{0, 1\}^3$ with Hadamard sign characters $x_a = 2a - 1, x_b = 2b - 1, x_c = 2c - 1 \in \{-1, +1\}$ evaluated across $S$ paired seeds (identical data-order PRNG stream per seed; architecture-dependent tensor shapes), let $Y^{(s)}_{abc}$ be the held-out cross-entropy (nats) of vertex $(a, b, c)$ on seed $s$. The normalized Yates transform (divisor $4 = 2^{3-1}$) defines:

$$
E_A^{(s)} = \frac{1}{4}\sum_{a,b,c} x_a Y^{(s)}_{abc}, \quad \dots, \quad
E_{AB}^{(s)} = \frac{1}{4}\sum_{a,b,c} x_a x_b Y^{(s)}_{abc}, \quad \dots, \quad
E_{ABC}^{(s)} = \frac{1}{4}\sum_{a,b,c} x_a x_b x_c Y^{(s)}_{abc}.
$$

With $\bar{Y}_{abc} = \frac{1}{S}\sum_{s=1}^S Y^{(s)}_{abc}$, $\bar{Y}_{\cdots} = \frac{1}{8}\sum_{a,b,c}\bar{Y}_{abc}$, and $\bar{E}_e = \frac{1}{S}\sum_{s=1}^S E_e^{(s)}$ ($e \in \mathcal{E}$), orthogonality on $H_8$ gives Parseval's descriptive cell-mean sum-of-squares identity (verified to $\le 4.5\times 10^{-16}$):

$$
\mathrm{SS}_{\text{cells}} \triangleq \sum_{a,b,c \in \{0,1\}} \bigl(\bar{Y}_{abc} - \bar{Y}_{\cdots}\bigr)^2 \;=\; 2 \sum_{e \in \mathcal{E}} \bar{E}_e^2, \qquad \text{Descriptive } \%SS(e) = \frac{2\bar{E}_e^2}{\mathrm{SS}_{\text{cells}}} \times 100\%.
$$

Because $\%SS(e)$ is quadratic in $\bar{E}_e$ (and descriptive, since $\mathbb{E}[\bar{E}_e^2] = \mu_e^2 + \sigma_e^2/S$), small linear interactions appear quadratically compressed when main effects are large (e.g., `0.11%` quadratic $\mathrm{SS}$ share corresponds to `~5.7%` linear corner sub-additivity). Expanding the corner additivity residual $R_{\text{int}}^{(s)} \triangleq (Y^{(s)}_{111} - Y^{(s)}_{000}) - \sum_{i \in \{100,010,001\}}(Y^{(s)}_i - Y^{(s)}_{000}) = Y^{(s)}_{111} - Y^{(s)}_{100} - Y^{(s)}_{010} - Y^{(s)}_{001} + 2 Y^{(s)}_{000}$ on $H_8$ ($\sum w\,x_a x_b = +4$, $\sum w\,x_a x_b x_c = -4$) yields the exact algebraic identity (verified across all cubes to $\le 1.8\times 10^{-15}$):

$$
R_{\text{int}}^{(s)} \;=\; 2\Bigl(E_{AB}^{(s)} + E_{AC}^{(s)} + E_{BC}^{(s)}\Bigr) - 2 E_{ABC}^{(s)}.
$$

Two-sided paired Student-$t$ $p$-values are computed via the Abramowitz–Stegun 26.7.3/26.7.4 closed-form finite trigonometric recurrence (`< 10^{-12}` absolute error across all integer $df \ge 1$), step-down Holm–Bonferroni is applied to unrounded internal $p$-values (displayed to 6 significant figures in JSON), and `omri.core.stats.sign_flip_pvalue` enumerates all $2^S$ sign vectors exhaustively for $1 \le S \le 15$ (`seed` unused).

### 1.2 Exact Zero-Parameter-Discrepancy (`0`-Scalar-Diff) `Sparse MoE` vs `Dense` Accounting

For `C2` `1`-Shared ($d_{\text{sh}}$) + `Top-2/6` Routed ($N_E = 6$, width $d_{\text{exp}}$) bias-free `ReLU²` `Sparse MoE` with bias-free linear router $W_{\text{router}} \in \mathbb{R}^{N_E \times D}$ (and non-trainable sign-balanced load buffer $b_{\text{router}} \in \mathbb{R}^{N_E}$), per-layer trainable FFN parameters equal $2 D d_{\text{sh}} + N_E D + 2 N_E D d_{\text{exp}} = 2 D (d_{\text{sh}} + 6 d_{\text{exp}} + 3)$, while `(6 - 2) = 4` routed experts per layer ($4 \times 2 D d_{\text{exp}} = 8 D d_{\text{exp}}$ params/layer) remain inactive on each token. Setting bias-free `Dense` FFN width to $d_{\text{ff}}^{\star} = d_{\text{sh}} + 6 d_{\text{exp}} + 3$ yields **exact zero scalar parameter discrepancy**:

| Parameter & Active-Compute Ledger | **Tier 1 (`L = 6, D = 256, V = 65,536` tied)** | **Tier 2 (`L = 24, D = 1280, V = 65,536` tied)** |
|:----------------------------------|:-----------------------------------------------|:-------------------------------------------------|
| `MoE` Shared / Routed / Active Width | $d_{\text{sh}} = 384,\; N_E \times d_{\text{exp}} = 6 \times 256,\; d_{\text{act}} = 896$ | $d_{\text{sh}} = 1920,\; N_E \times d_{\text{exp}} = 6 \times 1280,\; d_{\text{act}} = 4480$ |
| `0`-Diff `Dense` Width $d_{\text{ff}}^{\star}$ | **$d_{\text{ff}}^{\star} = 384 + 1536 + 3 = \mathbf{1923}$** (`984,576` FFN/layer) | **$d_{\text{ff}}^{\star} = 1920 + 7680 + 3 = \mathbf{9603}$** (`24,583,680` FFN/layer) |
| Tied Embedding / Shared Non-FFN Params | `16,777,216` emb + `1,898,368` non-FFN (`A4` base) | `83,886,080` emb + `163,833,600` non-FFN (`+Conv1D`) |
| **Exact Total Trainable Params (`MoE == Dense`)** | **`24,583,040 == 24,583,040` (`0` scalar diff)** | **`837,729,280 == 837,729,280` (`0` scalar diff)** |
| **Exact Non-Emb Trainable Params (`MoE == Dense`)** | **`7,805,824 == 7,805,824` (`0` scalar diff)** | **`753,843,200 == 753,843,200` (`0` scalar diff)** |
| Inactive Expert Params/Token ($L \cdot 8 D d_{\text{exp}}$) | `6 × 524,288 = 3,145,728` | `24 × 13,107,200 = 314,572,800` |
| **Active Non-Emb Params/Token (`% vs 0-Diff Dense`)** | **`4,660,096` (`-40.30%` non-emb vs `7,805,824`)** | **`439,270,400` (`-41.73%` non-emb vs `753,843,200`)** |
| **Active Total Params/Token (`% vs 0-Diff Dense`)** | **`21,437,312` (`-12.80%` total vs `24,583,040`)** | **`523,156,480` (`-37.55%` total vs `837,729,280`)** |
| Router Active Offset vs Active-Matched `Dense` | `+9,216` (`+0.043%` vs `21,428,096` `A4`) | `+184,320` (`+0.035%` vs `522,972,160` `S110`) |

---

## 2. Tier-1 Complete `102`-Run (`17 Arms × 6 Seeds`) Reference Results

All `31` new Tier-1 runs (`L = 6, D = 256, V = 65,536` tied, `T = 256`, `batch_size = 16`, `420` steps = `1,720,320` tokens/run, `AdamW` $\text{lr} = 8\times 10^{-4}, \beta=(0.9, 0.95), \text{wd}=0.05$, `BF16` autocast on `Tesla T4`; `Conv1D(k=4)` initialized identically to Tier 2 at $\delta_0 = [0,0,0,1]$) join Preprint #1's `72` archived runs. *Cross-batch sensitivity analysis:* On `seed = 20261215`, the `A4` canary gave `6.204701` vs archived `6.188370` ($|\Delta| = 0.016331$ nats; note `1` canary seed bounds combined session drift + GPU non-determinism). Because `110, 101, 011` are newly trained while `000, 100, 010, 001, 111` are archived, a uniform session offset $+\delta$ shifts $E_A, E_B, E_C$ by $+\delta/4$ (`~0.004` nats), $E_{AB,AC,BC}$ by $-\delta/4$ (`~-0.004` nats), and $E_{ABC}$ by $-3\delta/4$ (`~-0.012` nats, comparable to individual Tier-1 interaction estimates; the `80%`-power MDE for $E_{AC}$ at $\text{SD} = 0.0198, S=6$ is `~0.028` nats). By contrast, $R_{\text{int}}$ depends solely on archived vertices `(000, 100, 010, 001, 111)` and is **100% batch-clean**.

### 2.1 Tier-1 `8`-Vertex `A4` Cube + Standalone `A0 + Conv1D` + `0`-Diff `Dense-1923` (`S = 6` Paired Seeds)

| Cube Code `(A,B,C)` | Arm Identifier | Non-Emb / Total Params | `6`-Seed Mean `CE` (`± SD`) | Mean Per-Seed `PPL` | $\Delta\text{CE}$ vs `(0,0,0)` |
|:-------------------:|:---------------|-----------------------:|----------------------------:|--------------------:|-------------------------------:|
| `(0, 0, 0)` | `A4_plus_liquid_dt_origin_gate` *(archived)* | `4.65M` / `21.43M` | `6.213612 ± 0.029813` | `499.69` | `0.000000` |
| `(1, 0, 0)` | `A5a_plus_conv1d_only` *(archived)* | `4.66M` / `21.43M` | **`5.981820 ± 0.015803`** | **`396.20`** | **`-0.231792`** |
| `(0, 1, 0)` | `A5b_plus_q1418_qat_only` *(archived)* | `4.65M` / `21.43M` | `6.219348 ± 0.039589` | `502.71` | `+0.005737` |
| `(0, 0, 1)` | `A5c_plus_c2_sparse_moe_only` *(archived)* | `7.81M` / `24.58M` | **`6.149950 ± 0.031547`** | **`468.89`** | **`-0.063662`** |
| `(1, 1, 0)` | `A5ab_plus_conv1d_qat` *(new)* | `4.66M` / `21.43M` | **`5.980007 ± 0.022817`** | **`395.53`** | **`-0.233605`** |
| `(1, 0, 1)` | `A5ac_plus_conv1d_moe` *(new)* | `7.81M` / `24.59M` | **`5.933351 ± 0.016252`** | **`377.46`** | **`-0.280261`** |
| `(0, 1, 1)` | `A5bc_plus_qat_moe` *(new)* | `7.81M` / `24.58M` | **`6.150084 ± 0.023519`** | **`468.86`** | **`-0.063528`** |
| `(1, 1, 1)` | `A5_plus_c2_sparse_moe_qat` *(archived)* | `7.81M` / `24.59M` | **`5.930155 ± 0.016240`** | **`376.25`** | **`-0.283457`** |
| *Standalone* | `A0_vanilla_rwkv7` (`Uniform 64²`, *archived*) | `4.57M` / `21.35M` | `6.239963 ± 0.036514` | `512.84` | `+0.026352` |
| *Standalone* | `A0_plus_conv1d_only` *(new)* | `4.58M` / `21.36M` | **`5.980702 ± 0.025812`** | **`395.79`** | **`-0.232909`** |
| *`0`-Diff Dense* | `A4_plus_dense_matched_1923` *(new)* | **`7.81M` / `24.58M`** | **`6.176708 ± 0.035584`** | **`481.53`** | **`-0.036904`** |

### 2.2 Tier-1 Orthogonal Yates $2^3$ ANOVA Table (`48` Runs, `df = 5`, `7`-Test Holm–Bonferroni)

| Orthogonal Yates Contrast | Effect Mean (`nats`) | `95% CI` (`df = 5`) | Paired $t_5$ | Raw $p_t$ | `7`-Test $p_{\text{Holm}}$ | Exact Sign-Flip $p$ | Seeds `< 0` | Descriptive `%SS` |
|:--------------------------|---------------------:|:-------------------:|-------------:|----------:|---------------------------:|--------------------:|:-----------:|------------------:|
| **`Main A`: `Conv1D(k=4)`** | **`-0.226915`** | `[-0.2507, -0.2032]` | **`-24.548`** | **`2.092e-06`** | **`1.464e-05` (Sig.)** | **`0.03125`** | **`6 / 6`** | **`93.76%`** |
| **`Main B`: `Q14.18 QAT`** | `+0.000215` | `[-0.0066, +0.0071]` | `+0.081` | `0.938783` | `1.000000` | `1.00000` | `2 / 6` | `0.00%` |
| **`Main C`: `C2 Sparse MoE`** | **`-0.057812`** | `[-0.0748, -0.0408]` | **`-8.741`** | **`0.000325`** | **`0.001948` (Sig.)** | **`0.03125`** | **`6 / 6`** | **`6.09%`** |
| `2-Way AB`: `Conv1D × QAT` | `-0.002720` | `[-0.0138, +0.0084]` | `-0.629` | `0.556751` | `1.000000` | `0.59375` | `4 / 6` | `0.01%` |
| `2-Way AC`: `Conv1D × MoE` | `+0.008651` | `[-0.0122, +0.0295]` | `+1.069` | `0.333932` | `1.000000` | `0.34375` | `2 / 6` | `0.14%` |
| `2-Way BC`: `QAT × MoE` | `-0.001746` | `[-0.0102, +0.0067]` | `-0.534` | `0.616236` | `1.000000` | `0.59375` | `4 / 6` | `0.01%` |
| `3-Way ABC`: `Conv1D × QAT × MoE` | `+0.001055` | `[-0.0105, +0.0126]` | `+0.235` | `0.823855` | `1.000000` | `0.81250` | `3 / 6` | `0.00%` |
| *Unrounded Descriptive `%SS` Sums* | — | — | — | — | — | — | — | **Mains `99.84%` / Int `0.16%`** |
| *Batch-Clean Corner $R_{\text{int}}$ (unadjusted)* | `+0.006260` | `[-0.0325, +0.0450]` | `+0.415` | `0.695138` | *(unadjusted)* | `0.68750` | `1 / 6` | — |

---

## 3. Tier-2 Same-Batch `0.52B–0.84B` Early Pre-Training Probe (`L = 24, D = 1280, T = 1024` Primary)

All `27` Tier-2 runs (`9` arms $\times$ `3` paired seeds `20261215..20261217`) were trained in a single homogeneous session on `NVIDIA Tesla T4` (`sm_75`) GPUs (`0` cross-batch drift): `micro_batch = 2`, `grad_accum = 2` (`effective batch = 4 × 1024 = 4,096` tokens/step), `160` steps (`655,360` tokens/run), `BF16StateAdamW` (`FP32` master weights/gradients + `BF16`-stored moments upcast to `FP32` during updates, since Turing lacks native `BF16` tensor cores; `FP16` forward/backward autocast with `GradScaler`), cosine $\text{lr}: 3\times 10^{-4} \to 6\times 10^{-5}$ (`16`-step linear warmup, $\beta=(0.9, 0.95), \text{wd}=0.05$, gradient clip `1.0`). **Primary endpoint:** `CE @ T=1024` evaluated on the disjoint held-out `[0 : 8×1025]` prefix of `train_{en_edu,ru_wiki,code_py,math}.bin` (`32,768` tokens, from which secondary `Early [0:256]` and `Late [512:1024]` slice losses are also extracted). **Secondary endpoint:** `CE @ T=256` evaluated on the separate `duel_val_sets_v1.npz` benchmark (`0.17–0.22` nats lower baseline entropy than the raw shard prefix).

### 3.1 Same-Batch `0.52B–0.84B` Nine-Arm Ledger (`S = 3` Paired Seeds)

| Code | Arm Configuration (`L = 24, D = 1280`) | Total Params | Active Params/Tok | Primary `CE @ T=1024` (`± SD`) | Mean Per-Seed `PPL` | Secondary `CE @ 256` | Secondary `Late - Early` | MoE `MI` (`bits`) |
|:----:|:---------------------------------------|-------------:|------------------:|-------------------------------:|--------------------:|---------------------:|-------------------------:|------------------:|
| `000` | `Uniform 64² + 2-tap Boxcar + Dense 4480` | `522,849,280` | `522,849,280` | `8.083162 ± 0.084509` | `3,247.06` | `7.912001` | `+0.013084` | `0.0000` |
| `100` | `Uniform 64² + 4-tap FIR + Dense 4480` | `522,972,160` | `522,972,160` | **`7.650716 ± 0.052330`** | **`2,104.05`** | **`7.429893`** | **`-0.006545`** | `0.0000` |
| `010` | `Pyramid 64→128→256 + 2-tap + Dense 4480` | `522,849,280` | `522,849,280` | `8.092007 ± 0.111883` | `3,281.61` | `7.921927` | `+0.014475` | `0.0000` |
| `001` | `Uniform 64² + 2-tap + C2 Sparse MoE` | `837,606,400` | `523,033,600` | **`7.729927 ± 0.039549`** | **`2,276.63`** | `7.540005` | `+0.009828` | `0.0196` |
| `110` | `Pyramid 64→128→256 + 4-tap FIR + Dense 4480` | `522,972,160` | `522,972,160` | **`7.688095 ± 0.060755`** | **`2,184.88`** | `7.469977` | **`-0.007200`** | `0.0000` |
| `101` | `Uniform 64² + 4-tap FIR + C2 Sparse MoE` | `837,729,280` | `523,156,480` | **`7.330948 ± 0.022971`** | **`1,527.10`** | **`7.111338`** | **`-0.013151`** | `0.0126` |
| `011` | `Pyramid 64→128→256 + 2-tap + Sparse MoE` | `837,606,400` | `523,033,600` | **`7.737009 ± 0.041450`** | **`2,292.93`** | `7.547483` | `+0.008621` | `0.0153` |
| `111` | `Pyramid + 4-tap FIR + C2 Sparse MoE` | **`837,729,280`** | **`523,156,480`** | **`7.350542 ± 0.036031`** | **`1,557.72`** | `7.130996` | **`-0.018003`** | `0.0096` |
| **`11D`** | **`Pyramid + 4-tap FIR + Dense 9603 (0-Diff!)`** | **`837,729,280`** | **`837,729,280`** | **`7.522115 ± 0.050085`** | **`1,849.40`** | **`7.295544`** | `-0.004835` | `0.0000` |

### 3.2 Same-Batch `0.52B–0.84B` Yates $2^3$ ANOVA (`T = 1024` Primary & `T = 256` Secondary, `df = 2`)

| Orthogonal Yates Contrast (`0.52B–0.84B`) | Primary `T=1024` (`nats`) | `95% CI` (`df=2`) | Paired $t_2$ | Raw $p_t$ / $p_{\text{Holm}(7)}$ | Descriptive `%SS` | Secondary `T=256` (`nats`) |
|:------------------------------------------|--------------------------:|:-----------------:|-------------:|---------------------------------:|------------------:|---------------------------:|
| **`Main A`: `FIR4_identity_init_vs_boxcar2`** | **`-0.405451`** | `[-0.4670, -0.3439]` | **`-28.341`** | **`0.001243` / `0.008699` (Sig.)** | **`58.38%`** | `-0.444803` ($p_{\text{Holm}}=0.01042$) |
| **`Main B`: `Pyramid_State_64_128_256`** | `+0.018225` | `[-0.0186, +0.0551]` | `+2.128` | `0.167108` / `0.668430` | `0.12%` | `+0.019287` ($p_{\text{Holm}}=0.55974$) |
| **`Main C`: `C2_Sparse_MoE_837M`** | **`-0.341389`** | `[-0.4976, -0.1852]` | **`-9.404`** | **`0.011121`** / `0.066724` | **`41.39%`** | `-0.350994` ($p_t = 0.01307$) |
| `2-Way AB`: `FIR4 × Pyramid` | `+0.010262` | `[-0.0041, +0.0246]` | `+3.076` | `0.091421` / `0.457106` | `0.04%` | `+0.010955` |
| `2-Way AC`: `FIR4 × Sparse MoE` | `+0.012728` | `[-0.0360, +0.0615]` | `+1.123` | `0.378134` / `1.000000` | `0.06%` | `+0.022226` |
| `2-Way BC`: `Pyramid × Sparse MoE` | `-0.004887` | `[-0.0216, +0.0119]` | `-1.255` | `0.336194` / `1.000000` | `0.01%` | `-0.005719` |
| `3-Way ABC`: `FIR4 × Pyramid × MoE` | `-0.004006` | `[-0.0328, +0.0248]` | `-0.599` | `0.609987` / `1.000000` | `0.01%` | `-0.004495` |
| *Unrounded Descriptive `%SS` Sums* | — | — | — | — | **Mains `99.89%` / Int `0.11%`** | **Mains `99.80%` / Int `0.20%`** |
| *Corner Residual $R_{\text{int}}$ (unadjusted)* | `+0.044216` | `[+0.0114, +0.0770]` | `+5.800` | `0.028459` *(nominal)* | — | `+0.063173` ($p_t = 0.03054$) |

### 3.3 Zero-Parameter-Discrepancy (`0`-Scalar-Diff) `Sparse MoE` vs `Dense` Audit (`Holm(3)` & Joint `Holm(10)` Sensitivity)

| Tier & Endpoint | Exact Matched Params (`MoE == Dense`) | Active Non-Emb / Total Savings | Apparent Gain (`MoE - ActDense`) | Width Effect (`TotDense - ActDense`) | **Early-Training `MoE` Advantage at `0`-Param Diff (`MoE - TotDense`)** |
|:----------------|--------------------------------------:|:-------------------------------|---------------------------------:|-------------------------------------:|------------------------------------------------------------------------:|
| **Tier 1 (`T=256`, `S=6`, cross-batch)** | **`24,583,040 == 24,583,040`** (`d_ff=1923`) | **`-40.30%` non-emb / `-12.80%` tot** | `-0.06366` ($p_{\text{Holm}(3)}=0.0380$) | `-0.03690` (`58.0%`, $p_{\text{Holm}(3)}=0.0600$) | `-0.02676` (`42.0%`, $p_t=0.0300, p_{\text{Holm}(3)}=0.0600$, sign-flip `0.0625`) |
| **Tier 2 Primary (`T=1024`, `S=3`, same-batch)** | **`837,729,280 == 837,729,280`** (`d_ff=9603`) | **`-41.73%` non-emb / `-37.55%` tot** | **`-0.33755`** ($p_{\text{Holm}(3)}=\mathbf{0.0102}$) | **`-0.16598`** (`49.2%`, $p_{\text{Holm}(3)}=\mathbf{0.0102}$) | **`-0.17157` (`50.8%`, $p_t=0.00432, p_{\text{Holm}(3)}=\mathbf{0.01023}, p_{\text{Holm}(10)}=\mathbf{0.03025}$)** |
| *Tier 2 Secondary (`T=256`, `S=3`, same-batch)* | `837,729,280 == 837,729,280` (`d_ff=9603`) | `-41.73%` non-emb / `-37.55%` tot | `-0.33898` ($p_{\text{Holm}(3)}=0.0119$) | `-0.17443` (`51.5%`, $p_{\text{Holm}(3)}=0.0094$) | `-0.16455` (`48.5%`, $p_t=0.01767, p_{\text{Holm}(3)}=0.01767$) |

---

## 4. Mechanistic Interpretation, Required Future Controls, and Limitations

1. **DSP Mechanism (`2`-Tap Boxcar Nyquist Null vs Identity-Initialized `4`-Tap FIR):** Baseline $0.5(h_t + h_{t-1})$ has transfer response $|\cos(\omega/2)|$ (`-3 dB` at $f_s/4$, complete spectral null $-\infty\text{ dB}$ at Nyquist $\omega = \pi$). Off-identity past-tap energy $\sum_{\tau=-3}^{-1}\|w_\tau\|_2^2 / \sum_{\tau=-3}^0\|w_\tau\|_2^2 \in [2.6\times 10^{-5}, 4.0\times 10^{-5}]$ at `160` steps shows that `Factor A`'s `-0.4055`-nat gain (and secondary paired shift of `-0.0227 ± 0.0088` SD nats in $\text{CE}_{[512:1024]} - \text{CE}_{[0:256]}$, $t_2 = -4.49$, unadjusted $p_t = 0.0462$) acts primarily by removing the `2`-tap boxcar blur.
2. **Early-Training Optimization Conditioning vs Asymptotic Capacity:** At `655,360` tokens (`7.82\times 10^{-4}` tok/param, `batch = 4 × 1024` tokens/step, `CE ≈ 7.33–8.09` nats), models operate in an early optimization regime rather than a capacity-saturated Chinchilla regime (`~16.8B` tokens), and routing `MI` is `0.0096–0.0196` bits. Thus `S111 - S11D = -0.1716` nats reflects **early optimization-speed conditioning** (e.g., `1/\sqrt{1280}` vs `1/\sqrt{9603}` output fan-in scaling and per-expert gradient updates under fixed $\text{lr} = 3\times 10^{-4}$). Isolating semantic routing at asymptotic convergence requires four follow-up controls: (i) frozen-random/hash-routed `MoE`, (ii) per-width $\mu$P/LR sweeps on `Dense-9603`, (iii) $S \ge 6$ paired seeds at `0.52B–0.84B` ($p_{\min} \le 0.03125$), and (iv) $\ge 10^9$–$10^{10}$ token horizons with unified factors across scales.
3. **Self-Deposited Preprint Notice:** This manuscript is a self-deposited scientific preprint and has not yet undergone external journal or conference peer review.

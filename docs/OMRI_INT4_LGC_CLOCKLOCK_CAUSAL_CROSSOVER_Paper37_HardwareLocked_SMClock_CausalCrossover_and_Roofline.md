# Locked GPU-Clock (`nvidia-smi -lgc`) Causal SM-Frequency Crossover, Phenomenological Inverse-Clock Decomposition, and Profiler Inflation for Packed INT4 vs FP16 Split-K Decode on `Tesla T4 (sm_75)`

**OMRI Preprint #37 (`OMRI-INT4-LGC-CLOCKLOCK-CAUSAL-CROSSOVER`) · Release `OMRI v1.3.8` · Author: Mike Mantush (`ORCID: 0009-0004-8539-6661`)**

> **Notice — Self-Deposited Preprint (Not Peer-Reviewed):** This manuscript is an open, self-deposited research preprint archived on CERN Zenodo (not peer-reviewed). All scripts, external pre-registration, pure-NumPy verifier, raw per-block hardware telemetry, and LF-only `pip freeze` artifacts are publicly released for independent falsification.

---

## Abstract

Prior observational comparisons of coalesced INT4 (`V11`) versus FP16 (`FP16_SplitK`) ragged Split-K decode attention on `Tesla T4 (sm_75)` (Preprints `#35`–`#36`) were confounded by dynamic voltage/frequency scaling (DVFS). Preprint `#36` (`10.5281/zenodo.25872373`, permanently frozen) assumed without testing that free-tier Colab `Tesla T4` runtimes forbid locked GPU clocks (`nvidia-smi -lgc`; distinct from application clocks `-ac`). Live testing on `2027-01-02` verified `uid=0(root)` and `nvidia-smi -pm 1 / -lgc <f>,<f> / -rgc` (`rc=0`; availability remains environment-dependent). Under external pre-registration Amendment v2 (`10.5281/zenodo.25894352`, parent v1 `10.5281/zenodo.25893952`, `0` violations across all `24/24` fresh confirmatory shards launched `+323 s` post-v2, verifier hashed pre-DOI), we execute a counterbalanced (`12 asc / 12 desc`), `24`-model bank-disjoint causal clock intervention (`16 GQA + 8 MHA`, `0 B` CPU offload, `0` spills, `24/24` `rgc_rc == 0`, `24` sequentially recycled Colab GPU UUIDs). Across the full-rank (`rank = 3`) contrast family over `[r_iso(585), r_iso(900), r_iso(1200), r_e2e(585), r_e2e(900)]` (`r = ln(T_V11 / T_FP16)`; `Holm(3)`, `alpha_FWER = 0.05`, exact `2^24` two-sided sign-flip):

- **`H1` (`Iso K=8192` differential SM-clock elasticity `585→1200 MHz`, `576/576` valid blocks, `0` retries, `0/477` bad `10 Hz` polls):** mean **`-0.289865`** (median `-0.169139`, SD `0.314737`, `d_z = -0.9210`, `19` neg / `5` pos, BCa 95% CI `[-0.4230, -0.1762]`, exact `p_2s = 1.049e-04`, **`p_Holm = 2.098e-04`**, LOLO `24/24`). **Rejects `n=24` global null, but non-homogeneous bimodal mixture** (`MHA G=1`: `-0.689`, `G=2`: `-0.331`, `G=3`: `-0.107`, `G≥4`: `≈ 0`; `GQA`-only raw `p = 0.0269`, not significant under within-stratum Holm); `14`-shape clustering (`2^14`) is borderline (`p_Holm = 0.041992`, Wilcoxon `p = 0.057983`, sign `p = 0.423950`).
- **`H2` (`Iso K=8192` unnormalized difference of adjacent log-frequency secant slopes via `900 MHz`):** mean **`-0.057302`** (median `+0.003513`, SD `0.208400`, `d_z = -0.2750`, `12` neg / `12` pos, BCa 95% CI `[-0.1545, +0.0104]`, exact `p_2s = 0.196281`, **`p_Holm = 0.196281`**). **Null NOT rejected** (opposite-sign cancellation: `GQA` `-0.111` vs `MHA` `+0.050`; no formal curvature power analysis performed).
- **`H3` (`E2E-16 K=2048` assigned clock-lock DiD `585→900 MHz`, `384/384` endpoint-gated blocks, `25` retries, `634/3,051` transient mid-block `10 Hz` poll hits):** mean **`-0.012283`** (`~1.22%` relative shift; median `-0.006638`, SD `0.011287`, `d_z = -1.0882`, `24` neg / `0` pos, BCa 95% CI `[-0.0177, -0.0087]`, exact `2^24` discrete floor `p_2s = 2/2^24 = 1.192e-07`, **`p_Holm = 3.576e-07`**, LOLO `24/24`; post-hoc `0`-observed-bad-poll subset `n=16/24`: mean `-0.008311`, `16/16` neg, exact `2^16` floor `p_2s = 2/2^16 = 3.052e-05`). **Rejects**, with **matched-interval (`585→900 MHz`) attenuation `0.1068×`** relative to auxiliary `Iso` `585→900` DiD `mean(r_iso(900) - r_iso(585)) = -0.114985` (cross-interval vs `Iso` `585→1200` DiD `-0.208258` is `0.0590×`).

Geometric-mean `Iso` ratio `R = T_V11 / T_FP16` shifts monotonically from **`1.0621×`** (`585 MHz`) → **`0.9467×`** (`900 MHz`) → **`0.8624×`** (`1200 MHz`); **`4/24` models (all `4/4` `G=2`) cross `1.000×`** in point estimate. At locked `1200 MHz` (`0x00`), **`FP16_best` profiler latency fits `t_on(n) = c_0 + c_1/n_rep`** (`R² = 0.9995`, fixed overhead `c_1 = 303.1 μs`, `ev_on/ev_off`: `2.760× → 1.050×`), **whereas `V11_best` is NOT described by `c_0 + c_1/n_rep`** (median `R² = 0.0475`, non-monotone `1.127× → 1.461× → 1.118× → 1.060×`, `n=1` outlier `9.366×` on `olmo2_1b_it`).

---

## 1. Protocol, Pre-Registration Amendment v1→v2 & Clock-Lock Hygiene

- **Amendment v1→v2 Disclosure (Zero Optional Stopping):** Under v1 (`10.5281/zenodo.25893952`), **only one model (`eurollm_1p7b_it` canary)** was executed before amendment; no other model's v1 data existed or were discarded. That canary passed `Block A` (`8/8`, `0/19` bad polls) and `Block B`, but revealed `70 W` `SwPowerCap` (`0x04`, `151/242` polls) in `Block C` (`E2E-16`) at `1200 MHz`. Synthetic `24`-layer `128k`-LM-head `CUDAGraph` characterization confirmed `0x00` across `{585, 750, 900} MHz` (`65.0–67.5 W`, `0/12` bad) and `0x04` at `1200 MHz` (`68.0–69.3 W`, `6/12` bad; `11/12` after `2048×2048` dense-GEMM warm-up). Amendment v2 (`10.5281/zenodo.25894352`, Concept **`10.5281/zenodo.25894351`**, `2027-01-02T09:44:42Z`, parent v1 `10.5281/zenodo.25893952`) left `Block A` and `Block B` unchanged, replaced dense pre-heating with clean `CUDAGraph` replay, moved confirmatory `Block C` (`H3`) to `{585, 900} MHz` (retaining `1200 MHz` `E2E-16` as a descriptive TDP-cap anchor), and **re-ran all `24/24` confirmatory shards fresh** (`min_shard_launch_utc = 2027-01-02T09:50:05Z`, `+323 s`, `0` violations).
- **Hardware & Sequential UUIDs:** One sequential `--max-workers 1` Colab `Tesla T4 (sm_75, GDDR6, 14.56 GiB, 0 B CPU offload)` worker per shard produced `24` unique GPU UUIDs due to Colab runtime recycling between models (not parallel contamination). Because physical board and model are confounded for between-model *levels*, primary inference relies strictly on *within-model* clock contrasts (board-to-board variance on the same model was not separately bounded via multi-UUID reruns). Wall-clock: `69.51–288.65 s`/model; peak VRAM: `2.669–9.152 GiB`; single unique sorted LF-line `pip freeze` SHA-256 (`ae5a8f4c4f336bb6...`, full LF file SHA-256 `2a01b1f13ae9685b...`).
- **Frozen Artifacts (`100%` Byte-Identical):** `#33` (`d1f6720607cd...`), `#34` (`d27e818ed8e2...`), `#35` (`ce05051aa6c6...`), `#36` (`a8936ede7ef4...`), `verify_paper36_numbers.py` (`77ade3e6b10e...`). Zero kernel retuning (`#36` select-locked `0`-spill common-support pairs carried forward).
- **Per-Clock Lock Hygiene Accounting (`|sm - target| ≤ 15 MHz`, `4990 ≤ mem ≤ 5010`, `throttle == 0x00` on BOTH `smi_pre` & `smi_post`, `rgc_rc = 0` on `24/24`, `n_spills = 0`, `tol=0` bytes verified):**

| Block & Clock | Valid / Possible Blocks | Min Valid / Model | Retries (Models) | `10 Hz` Poll Bad / Total Samples (Models) |
|---|---:|---:|---:|---:|
| **`Block A` `585 MHz`** | `192/192` | `8/8` | `0` (`0`) | `0/176` (`0`) |
| **`Block A` `900 MHz`** | `192/192` | `8/8` | `0` (`0`) | `0/153` (`0`) |
| **`Block A` `1200 MHz`** | `192/192` | `8/8` | `0` (`0`) | `0/148` (`0`) |
| **`Block C` `585 MHz`** | `192/192` | `8/8` | `2` (`1`) | `46/1264` (`5`) |
| **`Block C` `900 MHz`** | `192/192` | `8/8` | `23` (`7`) | `588/1787` (`8`) |

> **Important Block C Transparency Note:** Every one of the `384/384` retained `Block C` blocks passed BOTH `smi_pre` and `smi_post` zero-throttle gates (`0x00`), and `Block A` had **`0/477`** bad poll samples across all three clocks. However, continuous `10 Hz` polling caught transient mid-block `0x04 SwPowerCap` excursions during full-model `E2E-16` forward passes (`3.6%` at `585 MHz`, `32.9%` at `900 MHz`, concentrated on larger `3B–4B` models). The negative `H3` direction persists among the `16` models with no observed bad polls (`16/16` negative, mean `-0.008311`, post-intervention selection, exact `2^16` floor `2/2^16 = 3.052e-05`); undetected sub-100 ms excursions and differential capping effects on the full-cohort magnitude cannot be excluded. Interpret `H3` primarily as the effect of the **assigned clock-lock intervention** rather than perfectly maintained physical SM frequency.

- **Exact `3×5` Contrast Matrix (`rank = 3`, `iso_sub_gram_det = 195.334391`):** Let `r(f) = ln(T_V11(f) / T_FP16(f))`, `a = ln(900/585)`, `b = ln(1200/900)`. Over basis `[r_iso(585), r_iso(900), r_iso(1200), r_e2e(585), r_e2e(900)]`:

$$C = \begin{pmatrix} -1/(a+b) & 0 & 1/(a+b) & 0 & 0 \\ 1/a & -(1/a + 1/b) & 1/b & 0 & 0 \\ 0 & 0 & 0 & -1 & 1 \end{pmatrix}$$

Note `H1` and `H2` share `r_iso(585)` and `r_iso(1200)` and are **linearly independent** (not statistically independent / disjoint in support); `Holm(3)` does not require independence. The frozen pre-registered JSON retains legacy metadata keys `contrast_matrix: "I_3"`, `disjoint_estimands_verified: true`, `H2_iso_k8192_logfreq_curvature_kappa_900`, and unit string `d2_ln_ratio_per_d_ln_f_sm` byte-identically for pre-reg SHA integrity; mathematically `I_3` applies only to the derived `(H1, H2, H3)` vector, `H1`/`H2` are linearly independent (not statistically disjoint), and Row 2 of `C` is the **unnormalized secant-slope difference** `slope(900→1200) − slope(585→900)` (not divided by `(a+b)/2`). Exact `2^24` sign-flip p-values assume independence and sign-symmetry; because shared lineage and repeated `(h_q, h_kv, hd)` shapes induce dependence, `2^14` unique-shape clustering is reported alongside.

---

## 2. Confirmatory Results (`Holm(3)`, `n = 24`) & Pre-Registered Sensitivities

| Hypothesis | Unit (exact) | Mean | Median | SD | `d_z` | Neg/Pos | BCa 95% CI | Raw `p_2s` (`2^24`) | `p_Holm(3)` | Wilcoxon `p_2s` | Sign `p_2s` | LOLO | Reject |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`H1` Diff. SM Elasticity** | `Δ ln R / Δ ln f` | `-0.289865` | `-0.169139` | `0.314737` | `-0.9210` | 19/5 | `[-0.4230, -0.1762]` | `1.049e-04` | **`2.098e-04`** | `3.728e-04` | `0.006611` | `24/24` | **True** |
| **`H2` Secant-Slope Diff. `κ`** | `Δ(Δ ln R / Δ ln f)` | `-0.057302` | `+0.003513` | `0.208400` | `-0.2750` | 12/12 | `[-0.1545, +0.0104]` | `0.196281` | **`0.196281`** | `0.921809` | `1.000000` | `0/24` | **False** |
| **`H3` `E2E-16` DiD (`585→900`)** | `Δ ln R^E2E` | `-0.012283` | `-0.006638` | `0.011287` | `-1.0882` | 24/0 | `[-0.0177, -0.0087]` | `1.192e-07` | **`3.576e-07`** | `1.192e-07` | `1.192e-07` | `24/24` | **True** |

| Sensitivity / Stratum | `G` | `H1` Mean (`p_2s` / `p_Holm`) | `H2` Mean (`p_2s` / `p_Holm`) | `H3` Mean (`p_2s` / `p_Holm`) |
|---|---:|---:|---:|---:|
| Unique `(h_q, h_kv, hd)` shapes (`2^14`) | 14 | `-0.20323` (`0.020996` / `0.041992`) | `-0.07215` (`0.219360` / `0.219360`) | `-0.01185` (`1.221e-04` / `3.662e-04`) |
| Drop non-pow2 `hd` (`danube3, pleias`) | 22 | `-0.31715` (`7.772e-05` / `1.554e-04`) | `-0.05883` (`0.225494` / `0.225494`) | `-0.01153` (`4.768e-07` / `1.431e-06`) |
| `Block C` strictly `0`-bad-poll subset | 16 | — | — | `-0.00831` (`3.052e-05`, `16/16` neg) |
| `GQA` stratum (`k_2s = 1760/65536`†) | 16 | `-0.09024` (`0.026855`) | `-0.11111` (`0.073822`) | `-0.00927` (`3.052e-05`) |
| `MHA` stratum | 8 | `-0.68912` (`0.007812`) | `+0.05031` (`0.078125`) | `-0.01830` (`0.007812`) |
| Clock order `asc` vs `desc` (between-model) | 12/12 | `Δ=-0.00134` (`p=0.9905`) | `Δ=-0.03359` (`p=0.7153`) | `Δ=+0.00044` (`p=0.9335`) |
| Historical `#35` `V11_p34 / FP16_p33` parity | 24 | `-0.32182` (`4.673e-05`) | `-0.02460` (`0.603128`) | — |

† Coincidental integer equality verified directly: `GQA H1 k_2s = 1,760 / 65,536` (`2^16`) vs full-cohort `H1 k_2s = 1,760 / 16,777,216` (`2^24`). Note clock order is a between-model assignment (20,000-draw two-sample permutation `p`), so model-level carryover cannot be fully separated from family differences.

---

## 3. Phenomenological Inverse-Clock Decomposition (`T(f) = α + β / f_SM`) & `G=2` Crossings

Fitting 2 parameters `(α, β)` to 3 locked frequencies `{585, 900, 1200} MHz` (`mem = 5000 MHz` GDDR6, `1` residual df) yields **phenomenological** clock-invariant (`α`, mixing GDDR6 bandwidth + dispatch latency) and inverse-frequency (`β/f_SM`, SM-rate proxy) components — *not* uniquely identified hardware counters (implausibly small `α = 0.2 μs` at `G=12` and `2.9 μs` at `G=8` illustrate 1-df extrapolation uncertainty). The theoretical `INT4/FP16` arithmetic-intensity ratio is a fixed format constant (`4 / 1.0625 = 3.7647×` independent of `G`), so raw `AI_FP16 / AI_INT4` (`FLOPs/B`) are tabulated directly.

| Group | `n` | `AI_FP16 / AI_INT4` | `R_585` | `R_900` | `R_1200` | `e_V11` | `e_FP16` | `α_V11` | `α_FP16` | `f_cmp,V11(1200)` | `f_cmp,FP16(1200)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `G=1` | 8 | 1.0 / 3.8 | 0.8374× | 0.6169× | 0.5104× | -0.792 | -0.119 | 36.0 μs | 236.6 μs | 0.733 | 0.085 |
| `G=2` | 4 | 2.0 / 7.5 | 1.1150× | 1.0438× | 0.8791× | -0.917 | -0.599 | 14.6 μs | 64.0 μs | 0.885 | 0.531 |
| `G=3` | 1* | 3.0 / 11.3 | 1.3688× | 1.3977× | 1.2675× | -0.938 | -0.843 | 17.1 μs | 26.3 μs | 0.909 | 0.815 |
| `G=4` | 9 | 4.0 / 15.1 | 1.2228× | 1.2082× | 1.2187× | -0.914 | -0.919 | 15.4 μs | 16.0 μs | 0.879 | 0.881 |
| `G=8` | 1* | 8.0 / 30.1 | 1.1632× | 1.1796× | 1.1797× | -0.955 | -0.975 | 6.7 μs | 2.9 μs | 0.934 | 0.967 |
| `G=12` | 1* | 12.0 / 45.2 | 1.1669× | 1.1927× | 1.1748× | -0.984 | -0.996 | 4.2 μs | 0.2 μs | 0.969 | 0.998 |

`*` Single-model strata (`n=1`); reported descriptively without group-level inference.

### `G=2` Threshold Crossings Across `1.000×` (Per-Block `[min–max]` Across `8/8` Valid Blocks)

| `family_id` | `R_585 = T_V11/T_FP16` | `R_900 = T_V11/T_FP16` | `R_1200 = T_V11/T_FP16` |
|---|---:|---:|---:|
| `eurollm_1p7b_it` | 1.0392× [1.0364–1.0496] | 1.0128× [1.0068–1.0226] | 0.8826× [0.8747–0.8926] |
| `sarvam_1_2b` | 1.0992× [1.0876–1.1069] | 1.0583× [1.0449–1.0678] | 0.9123× [0.9034–0.9196] |
| `falcon3_1b_it` | 1.1634× [1.1587–1.1738] | 1.0513× [1.0377–1.0623] | 0.8670× [0.8552–0.8772] |
| `gemma2_2b_elm` | 1.1587× [0.8323–1.1651] | 1.0561× [1.0457–1.0665] | 0.8573× [0.8531–0.8699] |

---

## 4. `Block B` — Locked `1200 MHz` Profiler Inflation, `danube3` Arm-Matched Check & Descriptive `1590 MHz`

| `n_rep` | `V11_best` `ev_on / ev_off` median [min–max] | `FP16_best` `ev_on / ev_off` median [min–max] |
|---:|---:|---:|
| `1` | 1.127× [1.028–9.366] | 2.760× [1.456–4.546] |
| `5` | 1.461× [1.108–1.842] | 1.386× [1.096–1.692] |
| `20` | 1.118× [1.033–1.261] | 1.104× [1.060–1.242] |
| `50` | 1.060× [1.022–1.136] | 1.050× [1.025–1.127] |

- **Distinct Fit Models (no symbol collision):** The amortization model fits *per-replay profiler-on latency* `t_on(n) = c_0 + c_1 / n_rep` (`c_0` in `μs`, `c_1` fixed overhead in `μs`), distinct from the tabulated `ev_on/ev_off` ratios above and from the affine total-time fit `T_tot(n) = a + b · n` (`a` in `μs`, `b` in `μs/replay`).
  - **`FP16_best` supports `c_0 + c_1/n_rep`:** median `c_1 = 303.08 μs`, median `R² = 0.9995`, locked `1200 MHz` affine `R²` median `1.000000` (min `0.999891`).
  - **`V11_best` does NOT follow `c_0 + c_1/n_rep`:** median `R² = 0.0475`, median `c_1 = 12.37 μs`, non-monotone ratio (`1.127× → 1.461× → 1.118× → 1.060×`, `n=1` outlier `9.366×` on `olmo2_1b_it`). Its separate locked `1200 MHz` affine replay curve fits tightly (median `R² = 1.000000`, min `0.999941`).
- **`danube3_4b_b` Arm-Matched Descriptive Comparison (`#36` Unlocked vs `#37` Locked `1200 MHz`, `0x00`; `n=5` points, `3` residual df — descriptive only, not confirmatory):**

| `#37` Role (`#36` Arm Key) | `#36` Unlocked `R²` | `#36` `10×` Resid | `#37` Locked `R²` | `#37` `a` (`μs`) | `#37` `b` (`μs/rep`) |
|---|---:|---:|---:|---:|---:|
| `FP16_best` (`FP16__tn16_s32_nw4`) | `0.940807` | `+1742.637 μs` | **`0.999891`** | `39.277 μs` | `757.785 μs/rep` |
| `FP16_p33` (`FP16__tn32_s32_nw2`) | `0.999986` | `+17.796 μs` | **`0.999990`** | `22.296 μs` | `552.046 μs/rep` |
| `V11_best` (`V11__tn16_s32_nw4`) | `0.993408` | `-509.746 μs` | **`0.999941`** | `4.895 μs` | `606.034 μs/rep` |
| `V11_p34` (`V11__tn32_s32_nw8`) | `0.999101` | `-303.450 μs` | **`1.000000`** | `18.631 μs` | `912.733 μs/rep` |

- **Descriptive `1590 MHz` Anchor (EXCLUDED from confirmatory tests):** `7/24` models saw `0x04 SwPowerCap` (remaining `17/24` stayed `0x00`); overall median achieved clock `1590.0 MHz`, descriptive ratio `0.8379×`. Throttled models:

| `family_id` | `G` | Achieved SM Med | Descriptive `R` |
|---|---:|---:|---:|
| `mellum_4b_py` | `G=1` | `1590.0 MHz` | `0.4321×` |
| `sailor_1p8b_c` | `G=1` | `1560.0 MHz` | `0.4701×` |
| `salamandra_2b_it` | `G=1` | `1590.0 MHz` | `0.4663×` |
| `pleias_3b_prev` | `G=4` | `1582.5 MHz` | `1.6802×` |
| `danube3_4b_b` | `G=4` | `1342.5 MHz` | `0.9261×` |
| `kanana2_3b_it` | `G=4` | `1522.5 MHz` | `1.0122×` |
| `midm2_mini_it` | `G=4` | `1582.5 MHz` | `1.0020×` |

---

## 5. `Block C` — `E2E-16 K=2048` Transfer & Per-Model Ledger

- **`Block C` (`24/24` OK, `24/24` `CUDAGraph`):** Geometric mean `R^E2E` shifts **`1.00297×`** (`585 MHz`) → **`0.99072×`** (`900 MHz`), `E2E` DiD mean **`-0.012283`** vs matched-span `Iso 585→900` DiD **`-0.114985`** (**attenuation `0.1068×`**; cross-interval vs `Iso 585→1200` `-0.208258` is `0.0590×`). At descriptive `1200 MHz` `E2E-16` (EXCLUDED from `H3`), **`13/24`** models hit `0x04 SwPowerCap` (`11/24` stayed `0x00`; median achieved `1155.0 MHz`, median power `65.82 W`).

*Columns `R_585..R_1200` are Block A `Iso K=8192` **ratios** (`T_V11/T_FP16`, not logarithms); `H1`, `H2` are derived from `ln R` of Block A; `R^E2E` and `H3` are from Block C `E2E-16 K=2048`. All `24/24` shards returned `rgc_rc = 0`.*

| `family_id` | Grp | `G` | `hd` | Ord | `V11`/`FP16` cfg | `R_585` | `R_900` | `R_1200` | `H1` | `H2` | `R^E2E 585→900` | `H3` | `e_V11/e_FP16` | Flip |
|---|---|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `smollm2_1p7b_it` | `MHA` | 1 | 64 | `asc` | `tn32_s32_nw2`/`tn32_s16_nw2` | 0.8735× | 0.6426× | 0.5162× | -0.7322 | -0.0484 | 0.9938×→0.9724× | -0.0218 | -0.875/-0.144 | no |
| `stablelm2_1p6b_c` | `MHA` | 1 | 64 | `desc` | `tn32_s32_nw2`/`tn32_s16_nw2` | 0.8719× | 0.6399× | 0.5167× | -0.7282 | -0.0250 | 0.9947×→0.9703× | -0.0249 | -0.875/-0.148 | no |
| `ds_coder_1p3b_it` | `MHA` | 1 | 128 | `asc` | `tn32_s32_nw2`/`tn32_s16_nw2` | 0.8501× | 0.6262× | 0.5230× | -0.6761 | +0.0831 | 0.9891×→0.9696× | -0.0198 | -0.792/-0.114 | no |
| `llmjp3_3p7b_it` | `MHA` | 1 | 128 | `desc` | `tn32_s32_nw2`/`tn32_s16_nw2` | 0.8118× | 0.5839× | 0.4823× | -0.7246 | +0.1003 | 0.9873×→0.9698× | -0.0179 | -0.792/-0.065 | no |
| `mellum_4b_py` | `MHA` | 1 | 128 | `asc` | `tn32_s32_nw2`/`tn32_s16_nw2` | 0.8045× | 0.5773× | 0.4809× | -0.7160 | +0.1354 | 0.9873×→0.9699× | -0.0178 | -0.779/-0.058 | no |
| `olmo2_1b_it` | `MHA` | 1 | 128 | `desc` | `tn32_s32_nw2`/`tn32_s16_nw2` | 0.8355× | 0.6271× | 0.5250× | -0.6468 | +0.0479 | 0.9925×→0.9793× | -0.0133 | -0.758/-0.109 | no |
| `sailor_1p8b_c` | `MHA` | 1 | 128 | `asc` | `tn32_s32_nw2`/`tn32_s16_nw4` | 0.8140× | 0.6219× | 0.5208× | -0.6216 | +0.0082 | 0.9899×→0.9673× | -0.0230 | -0.793/-0.171 | no |
| `salamandra_2b_it` | `MHA` | 1 | 128 | `desc` | `tn32_s32_nw2`/`tn32_s16_nw2` | 0.8406× | 0.6197× | 0.5204× | -0.6675 | +0.1010 | 0.9887×→0.9811× | -0.0077 | -0.795/-0.125 | no |
| `eurollm_1p7b_it` | `GQA` | 2 | 128 | `asc` | `tn32_s32_nw2`/`tn32_s16_nw2` | 1.0407× | 1.0134× | 0.8814× | -0.2313 | -0.4235 | 1.0042×→1.0007× | -0.0035 | -0.890/-0.672 | YES |
| `sarvam_1_2b` | `GQA` | 2 | 128 | `desc` | `tn16_s32_nw2`/`tn32_s16_nw2` | 1.0990× | 1.0569× | 0.9117× | -0.2601 | -0.4230 | 1.0137×→1.0086× | -0.0051 | -0.916/-0.669 | YES |
| `falcon3_1b_it` | `GQA` | 2 | 256 | `asc` | `tn32_s32_nw4`/`tn32_s32_nw4` | 1.1654× | 1.0506× | 0.8677× | -0.4106 | -0.4240 | 1.0050×→1.0000× | -0.0050 | -0.918/-0.521 | YES |
| `gemma2_2b_elm` | `GQA` | 2 | 256 | `desc` | `tn32_s32_nw4`/`tn32_s32_nw4` | 1.1595× | 1.0551× | 0.8566× | -0.4213 | -0.5052 | 1.0044×→1.0023× | -0.0022 | -0.935/-0.529 | YES |
| `hermes3_l32_3b` | `GQA` | 3 | 128 | `asc` | `tn32_s32_nw2`/`tn32_s16_nw2` | 1.3688× | 1.3977× | 1.2675× | -0.1070 | -0.3885 | 1.0253×→1.0222× | -0.0031 | -0.938/-0.843 | no |
| `apertus11_1p5b_it` | `GQA` | 4 | 64 | `desc` | `tn32_s32_nw2`/`tn32_s32_nw2` | 1.2310× | 1.2368× | 1.2402× | +0.0104 | -0.0012 | 1.0051×→1.0035× | -0.0016 | -0.908/-0.919 | no |
| `exaone4_1p2b` | `GQA` | 4 | 64 | `asc` | `tn32_s32_nw2`/`tn32_s32_nw2` | 1.2337× | 1.2163× | 1.2260× | -0.0087 | +0.0605 | 1.0079×→1.0042× | -0.0037 | -0.913/-0.903 | no |
| `pleias_3b_prev` | `GQA` | 4 | 96 | `desc` | `tn16_s32_nw2`/`tn16_s32_nw2` | 1.6779× | 1.7160× | 1.7159× | +0.0311 | -0.0524 | 1.0425×→1.0193× | -0.0226 | -0.903/-0.936 | no |
| `danube3_4b_b` | `GQA` | 4 | 120 | `asc` | `tn16_s32_nw4`/`tn16_s32_nw4` | 0.9684× | 0.9687× | 0.9611× | -0.0105 | -0.0285 | 0.9899×→0.9718× | -0.0185 | -0.992/-0.982 | no |
| `fox1_1p6b_it` | `GQA` | 4 | 128 | `desc` | `tn32_s32_nw2`/`tn32_s32_nw2` | 1.2831× | 1.2381× | 1.2627× | -0.0223 | +0.1512 | 1.0052×→1.0022× | -0.0029 | -0.914/-0.887 | no |
| `glm_edge_4b_c` | `GQA` | 4 | 128 | `asc` | `tn32_s32_nw2`/`tn32_s32_nw2` | 1.1327× | 1.1257× | 1.1471× | +0.0176 | +0.0800 | 1.0044×→0.9859× | -0.0186 | -0.932/-0.947 | no |
| `hymt2_1p8b` | `GQA` | 4 | 128 | `desc` | `tn32_s32_nw2`/`tn32_s32_nw2` | 1.3177× | 1.2614× | 1.2754× | -0.0455 | +0.1398 | 1.0048×→1.0029× | -0.0019 | -0.941/-0.891 | no |
| `kanana2_3b_it` | `GQA` | 4 | 128 | `asc` | `tn32_s32_nw2`/`tn32_s32_nw2` | 1.1359× | 1.1140× | 1.1281× | -0.0096 | +0.0887 | 1.0083×→1.0028× | -0.0056 | -0.906/-0.893 | no |
| `midm2_mini_it` | `GQA` | 4 | 128 | `desc` | `tn32_s32_nw2`/`tn32_s32_nw2` | 1.1390× | 1.1202× | 1.1348× | -0.0051 | +0.0838 | 1.0069×→0.9598× | -0.0479 | -0.941/-0.934 | no |
| `minicpm5_2b_b` | `GQA` | 8 | 128 | `asc` | `tn32_s32_nw2`/`tn32_s32_nw2` | 1.1632× | 1.1796× | 1.1797× | +0.0196 | -0.0322 | 1.0130×→1.0087× | -0.0043 | -0.955/-0.975 | no |
| `starcoder2_3b` | `GQA` | 12 | 128 | `desc` | `tn32_s32_nw2`/`tn32_s32_nw2` | 1.1669× | 1.1927× | 1.1748× | +0.0095 | -0.1032 | 1.0091×→1.0071× | -0.0020 | -0.984/-0.996 | no |

---

## 6. Independent Reproducibility, Provenance & Procedural Note

- **Pure-NumPy Verifier (`0` GPU, `0` internet):** `ALL_CHECKS_PASSED | prereg=10.5281/zenodo.25894352 | ok=24/24 | shapes=14 | H1=-0.28986(pH=0.000209808) | H2=-0.05730(pH=0.196281) | H3=-0.01228(pH=3.57628e-07) | pow2_G=22 | blockB=24 | blockC=24 | rgc_nz=0 | order=12/12`
- **SHA-256 Digests:**
  - `results/sprint3_live/omri_paper37_empirical.json`: `b78fcc7c14edf843d41a13198b39851979eb5b176aaa203ee27cce083f61e5de`
  - `results/sprint3_live/omri_paper37_sensitivity_and_stats.json`: `0e119ff7412eab8b83713db1512c58b0762772d0f9d89a1253ae892b23505744`
  - `results/sprint3_live/omri_paper37_prereg_sha256_manifest.json`: `c30220439da763302b978fb38e439b82085bc21d1ec41319a9084e8b9cd7f6eb`
  - `results/sprint3_live/omri_paper37_pip_freeze.txt` (LF-only): `2a01b1f13ae9685b5f3674fb96cb1a2a9b3b95c1e51c55bb734dee577b57211b`
  - `omri/instruments/int4_lgc_clocklock_causal_mri.py`: `e698a270b41b14cfe57d9c3798fb6465350a73944b30b441314c2b3f3ce51b7f`
  - `scripts/verify_paper37_numbers.py`: `489ca36e414911d073cdbe2f9ddfde8be54b978ed625009a5a628dfdff4fdbed`
- **Procedural Appendix:** Pre-execution multi-vendor design review (`9/9` unanimous Candidate `A` across `Anthropic`, `OpenAI`, `Google`, and `xAI` model endpoints via Kaggle Model Proxy, `omri_paper37_design_consilium.json`) locked the rank-3 contrast structure and pre-DOI verifier scope; review votes are procedural documentation, not empirical evidence.

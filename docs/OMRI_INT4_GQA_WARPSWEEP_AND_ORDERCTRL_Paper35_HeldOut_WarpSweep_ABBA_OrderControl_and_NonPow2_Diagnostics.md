# OMRI Preprint #35 (`OMRI-INT4-GQA-WARPSWEEP-AND-ORDERCTRL`): Held-Out Warp Sweep (`0`-Spill Default-`TILE_N` Grid), Counterbalanced `AB/BA` Order Control, `1×-vs-10×` Replay Gap & Non-Pow2 `head_dim` Diagnostics on Tesla T4 (`OMRI v1.3.5`)

**Author:** Mike Mantush (ORCID: [`0009-0004-8539-6661`](https://orcid.org/0009-0004-8539-6661)), Arkon Research  
**Software & Target Release:** `OMRI v1.3.5` (frozen `#33` `ragged_int4_splitk_mri.py` [`d1f6720607cdcee544561c949bed9b6526fcd508c6e403cb88b90f7e91fa863c`] + frozen `#34` `int4_gqa_fused_decode_mri.py` [`d27e818ed8e21b5abcac28218b71708dfd95b8b1b0c9e53ce828793cb9543be0`] + pre-registered `int4_gqa_warpsweep_orderctrl_mri.py` [`ce05051aa6c67776ed498af209e6eed0ec8f0f6d6a221c5a64973955b99dc8e7`]; `Apache-2.0` software, `CC-BY-4.0` paper/data)  
**External Pre-Registration DOI (Published *Strictly Before* Any `#35` LLM GPU Forward Pass):** [`10.5281/zenodo.25840055`](https://doi.org/10.5281/zenodo.25840055) (Concept [`10.5281/zenodo.25840054`](https://doi.org/10.5281/zenodo.25840054), UTC **`2026-12-31T16:13:55Z`**, internal `design_consilium`: `9/9` vote `{'A': 9}`, **`prereg_timestamp_violations = 0`**, first shard launch `2026-12-31T17:36:38Z` [`+4963 s` post-DOI], last launch `2026-12-31T23:31:09Z`)  
**Parent Studies:** Pre-registered methodological follow-up investigating four open questions from Preprint `#34` ([`10.5281/zenodo.25835124`](https://doi.org/10.5281/zenodo.25835124); SW `v1.3.4` [`10.5281/zenodo.25835076`](https://doi.org/10.5281/zenodo.25835076); pre-reg [`10.5281/zenodo.25832031`](https://doi.org/10.5281/zenodo.25832031)) and `#33` ([`10.5281/zenodo.25822548`](https://doi.org/10.5281/zenodo.25822548)).  
**Motto:** *`Science ≈ Result(Criticism) | Honesty, Reproducibility, Openness`*

> **Publication Status Disclosure:** Self-deposited CERN Zenodo scientific preprint; **not** peer-reviewed by an academic journal or conference. **`24/24` checkpoints completed `OK`** across **`23` unique GPU UUIDs** on ephemeral free-tier Google Colab **single-GPU Tesla T4 (`sm_75`, `14.56 GiB`, `0 B` CPU offload)** runs (`0 s` overlap; sequential UUID reuse: `sailor_1p8b_c` & `fox1_1p6b_it` (`+33.7 min` gap, `0 s` overlap); `torch 2.14.1+cu130`, `CUDA 13.0`, `triton 3.8.0`, `transformers 5.20.2`, **`1` shared `pip_freeze_lines_sha256`**, LF-only `pip_freeze.txt` `SHA-256: 9b8414e100ce73ec...`, `graph_capture_ok = 24/24`, `elapsed 71.09–241.58 s`, `VRAM 3.96–13.82 GiB`).
>
> **Headline Verdict & Architectural Heterogeneity (`I_3` `Holm(3)`, `G = 24`, exact `2^24` two-sided sign-flip, `α_FWER = 0.05`, matched CUDA-Graph `S=32`, randomized-block held-out warp selection over each arm's pre-DOI `0`-spill default-`TILE_N` subset of `{2, 4, 8}`):**
> - **Key Finding — `#34`'s Iso-8K Advantage Does Not Replicate After `Holm(3)` Under `0`-Spill Warp Sweep (`H1`, `H3` NS):** When `FP16_SplitK` joins the `0`-spill default-`TILE_N` sweep (`23/24` select `nw=2`; **note eligibility asymmetry on non-pow2 `hd`**: `danube3` `hd=120` has `FP16={2,8}` vs `V11={4,8}`, and `pleias` `hd=96` has `FP16={2,4,8}` vs `V11={4,8}`), **`H1` (`V11_bestnw / FP16_bestnw`, Iso `K=8192`) shifts to `+0.103275` (`1.1088×` slower, `16/24` slower, raw `p_2s = 0.041511`, `p_Holm = 0.083021`, `FAIL TO REJECT` after `Holm(3)`)**. Exploratory stratification reveals **complete directional separation (qualitative `G × kernel` interaction, confounded with `head_dim` [6/8 `MHA` have `hd=128`] and lineage)**: **`GQA` `16/16` slower (`1.2713×`, `p=3.05e-05`) vs `MHA` `8/8` faster (`0.8434×`, `p=0.007812`)** — *not* Simpson's paradox, because the pooled sign matches the majority `GQA` stratum. *(Secondary comparator: coalesced `V11_best` remains faster than `#33` `V00` at **`0.5928×`**, `23/24`; `V00 / FP16_best = 1.8658×`, `1/24` faster — only `danube3_4b_b`.)*
> - **`H2` (E2E-16 `K=2048` Held-Out `V11_bestnw / FP16_bestnw` — Only Confirmatory Rejection in Locked Sign-Flip Test):** mean **`-0.026382`** = **`0.9740×`** (`18/24` faster, **`p_Holm = 0.002886`**, `LOLO = 24/24` leave-one-model-out, leave-`fox1`-out `0.9799×`, reverse-fold `-0.01866` = `0.9815×`, reverse-fold `p_2s=0.003941`). **Subgroup & robustness nuance:** stronger and more consistent in **`MHA` (`8/8`, `0.9580×`, `p_2s=0.007812`, `54.2%` of *net pooled* log-sum `-0.6332`, `49.4%` of *gross negative* log-sum `-0.6953`)** while **`GQA` alone is inconclusive (`10/16`, `0.9820×`, `p_2s=0.133209`, `45.8%` of net pooled log-sum after `6` positive offsets, `50.6%` of gross negative log-sum; `fox1` alone is `-0.1666` = `47.3%` of `GQA`'s gross negatives)**; exact sign test `p=0.022656` (illustrative `×3 = 0.067968`, outside locked `I_3`, NS).
> - **`H3` (Iso `K=8192` Historical `#34 V11 / #33 FP16_nw2rule`):** mean **`+0.104117`** = **`1.1097×`** (`16/24` slower, `p_2s = 0.063837`, **`p_Holm = 0.083021`** via monotonicity enforcement, `FAIL TO REJECT`).
> - **Separate `MHA` `AB/BA` Equivalence Gate (`TOST ±0.002` log, not in `I_3` — inconclusive; insufficient observed precision):** `PTX SHA-256 identical = 8/8` (`ptx_identical_v11_eq_v01_count`). Null `(V11_a, V11_b)` mean bias `-0.001683` (`90% BCa [-0.016797, 0.015159]`, CI-half-width `0.0160` = `8.0×` margin, `TOST = False`, cohort `null_order = +0.06281` [`8/8` pos]); Cross `(V11, V01)` mean bias `-0.002443` (`90% BCa [-0.020911, 0.015762]`, CI-half-width `0.0183` = `9.2×` margin, `p_2s = 0.843750`, `TOST = False`, cohort `cross_order = +0.04549` [`8/8` pos]). Per-model order ranges: Null `+0.0328..+0.0882`, Cross `+0.0228..+0.0833`. Note: `|null bias|` reaches `0.0441` on single-replay `Iso` `MHA` (whereas counterbalanced `order` cancels in paired means and is not a calibrated `E2E` `H2` noise floor).
> - **`1× vs 10×` Replay Gap & Exploratory `torch.profiler` Summary (`K=8192`):** Marginal medians: `V11` `t_1 = 212.04 μs`, steady-state `(t_10−t_1)/9 = 203.70 μs`, intercept `9.01 μs` (`EMPTY`: `t_1 = 14.53 μs`, steady-state `1.79 μs`). In separate-pass `torch.profiler` `V11_best / FP16_best` (Table 4b), `G=1` (`MHA`) = `0.4595×` (`8/8`), `G=2` = `0.8383×` (`4/4` — **opposite sign** to `1×` Graph `1.2062×`, `0/4`, unexplained!), `G≥3` = `1.2406×` (`0/12`).

---

## Abstract

Preprint `#34` (`10.5281/zenodo.25835124`) left four methodological questions unresolved: (1) an asymmetric `FP16_SplitK` warp count (`nw=4/8` vs `#25/#33`'s `2/4`), (2) a small negative `MHA` identical-kernel difference (`V11/V01 = -0.00565`, `p=0.039`), (3) non-power-of-two `head_dim` outliers (`danube3_4b_b` `hd=120`, `pleias_3b_prev` `hd=96`), and (4) an unmeasured `~49.7 μs` gap between separate-pass `torch.profiler` device times and single-replay CUDA-Event medians. Here we keep frozen `#33` (`d1f6720607cdcee5...`) and `#34` (`d27e818ed8e21b5a...`) **100% byte-identical** and **investigate** all four open questions inside a pre-registered companion module (`int4_gqa_warpsweep_orderctrl_mri.py`, `ce05051aa6c67776...`, Pre-Reg DOI [`10.5281/zenodo.25840055`](https://doi.org/10.5281/zenodo.25840055), leaving Q2 inconclusive at `±0.002` log and Q4's `steady − profiler` residual open).

A pre-DOI synthetic `Tesla T4 (sm_75, triton 3.8.0)` spill census (`207` compilations across each model's **default `TILE_N`** [`32` for `hd<=128`, `16` for `hd=256`] plus `TILE_N=16` probes, `0` LLM weights) discovered **`11` spilling triples**, including **`FP16_SplitK` at `hd=120, nw=4, TILE_N=32` spilling `2` regs (`n_regs=168`)** — meaning that config would spill under the `#35` `triton 3.8.0` toolchain (no `#34` cubin compilation log was archived). Confirmatory `H1/H2` ran strictly on each arm's pre-DOI default-`TILE_N` `0`-spill subset of `{2, 4, 8}`, creating an **eligibility asymmetry** on non-pow2 `hd` (`danube3` `hd=120`: `V11={4,8}` vs `FP16={2,8}`; `pleias` `hd=96`: `V01/V11={4,8}` vs `FP16={2,4,8}`) and excluding `TILE_N=16` configs that are faster in exploratory diagnostics (Table 5). Across `24/24` homogeneous `T4` runs (`0` OOMs, `0` confirmatory spills, `0` `tol=0` byte or transpose failures), **`H1`** is `1.1088×` (`p_Holm=0.083021`, `NS` after `Holm(3)`; unadjusted `BCa 95% CI` excludes `0`; `GQA 16/16` slower vs `MHA 8/8` faster), **`H2`** is `0.9740×` (`p_Holm=0.002886`, stronger and more consistent in `MHA 8/8` than `GQA 10/16` faster NS; pooled exact sign test `p=0.022656`, outside `I_3`, illustrative Bonferroni-style `×3=0.067968` NS), and **`H3`** is `1.1097×` (`p_Holm=0.083021`, `NS`; unadjusted `BCa 95% CI` excludes `0`). Separate `MHA AB/BA` **did not establish equivalence at `±0.002` log** (insufficient observed precision; `90% BCa` CI half-widths `~8.0×/9.2×` margin).

---

## 1. Pre-DOI Spill Census & Protocol Governance

- **Frozen Controls & Pre-Registration:** `#33` (`d1f6720607cdcee544561c949bed9b6526fcd508c6e403cb88b90f7e91fa863c`), `#34` (`d27e818ed8e21b5abcac28218b71708dfd95b8b1b0c9e53ce828793cb9543be0`), `#35` (`ce05051aa6c67776ed498af209e6eed0ec8f0f6d6a221c5a64973955b99dc8e7`), `prespec` (`9b40e40c8d73fc79eb2429ccfb12765a7b9c6a196dd29f042f7bf1aca82d6b5e`), `empirical` (`905df4c1e0c9ef8fdf52e0fd712019fb425de200268d9c7cfb9ebc217525fa19`), `sensitivity` (`d722d00fcfb608fa5834d0e2f02badf2c6f59dd1f856d96ca65bf22e609c724c`), post-hoc `verifier` (`5ffc7bd0f47b40ebba6fb8a5834b1ff6c07a4967a56b4739f0f1f2a55d5a22dc`, *not* inside pre-reg manifest), `pip_freeze_lf` (`9b8414e100ce73ec1f8b1bbf05b78f074e19df6facd12585fbfb1cb739870780`).
- **Deterministic `0`-Spill Exclusion — All `11` Spilling Triples (from `207` Synthetic Compilations; *none* entered any confirmatory eligible set):**
  - Complete list: `V01 hd=96 G=1 TN=32 nw=2` (`sp=44`, `regs=255`); `V01 hd=96 G=4 TN=32 nw=2` (`sp=44`, `regs=255`); `V11 hd=96 G=4 TN=32 nw=2` (`sp=70`, `regs=255`); `FP16_SplitK hd=120 G=1 TN=32 nw=4` (`sp=2`, `regs=168`); `V01 hd=120 G=1 TN=16 nw=2` (`sp=10`, `regs=255`); `V01 hd=120 G=1 TN=32 nw=2` (`sp=4`, `regs=255`); `FP16_SplitK hd=120 G=4 TN=32 nw=4` (`sp=2`, `regs=168`); `V01 hd=120 G=4 TN=16 nw=2` (`sp=10`, `regs=255`); `V01 hd=120 G=4 TN=32 nw=2` (`sp=4`, `regs=255`); `V11 hd=120 G=4 TN=16 nw=2` (`sp=2`, `regs=255`); `V11 hd=120 G=4 TN=32 nw=2` (`sp=14`, `regs=255`).
  - Default-`TILE_N` eligible sets (`32` for `hd<=128`, `16` for `hd=256`): `hd=64, 128, 256` (all `G`): `[2, 4, 8]` across `FP16_SplitK`, `V01`, `V11`. `hd=96` (`pleias_3b_prev`): `V01/V11 = [4, 8]`, `FP16_SplitK = [2, 4, 8]`. `hd=120` (`danube3_4b_b`): `V01/V11 = [4, 8]`, `FP16_SplitK = [2, 8]`. Historical `#33` `nw2rule` (`nw=2` for `hd<=128`, `nw=4` for `hd=256`) is `0`-spill on all `24/24` models.
- **Equal-Byte Fidelity Carry-Over Note:** Quantization & packed storage bytes are `tol=0` identical to `#34` (`10.5281/zenodo.25835124`, Equal-Byte `K=2048` `KL_full = -0.323537` nats, `24/24` neg); verified inside every `#35` shard via `tol=0` backing bytes, `uint16` inverse-transpose parity, and `max_abs_err <= 2.5e-2` vs FP32 eager reference.
- **Selected Held-Out Warp Distributions (`tie-break = smaller nw`):** `Iso K=8192`: `V11={'2': 20, '4': 4}`, `FP16={'2': 23, '4': 1}` · `E2E-16 K=2048`: `V11={'2': 20, '4': 3, '8': 1}`, `FP16={'2': 19, '4': 3, '8': 2}`.

---

## 2. Per-Model Roster & Held-Out `H1–H3`

### Table 1. Per-Model Geometries, Selected Held-Out `nw` (`V11/FP16`, tie-break smaller `nw`), `H1–H3` (natural log `ln`), VRAM & Runtime

| `family_id` | Grp | (`H_q`,`H_kv`,`D`) | Iso `nw` (`V11/FP16`) | E2E `nw` (`V11/FP16`) | `H1` Iso held-out | `H2` E2E held-out | `H3` vs `#33 nw2rule`* | `VRAM / t` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `apertus11_1p5b_it` | **`GQA`** | (32,8,64) `G=4` | `2/2` | `2/2` (`CG`) | `+0.1986` (`1.220×`) | `-0.0143` (`0.986×`) | `+0.1971` (`1.218×`) | `9.00` / `106s` |
| `danube3_4b_b` | **`GQA`** | (32,8,120) `G=4` | `4/2` | `4/2` (`CG`) | `+0.2568` (`1.293×`) | `+0.0240` (`1.024×`) | `+0.6360` (`1.889×`) | `7.80` / `217s` |
| `eurollm_1p7b_it` | **`GQA`** | (16,8,128) `G=2` | `2/2` | `2/2` (`CG`) | `+0.2086` (`1.232×`) | `-0.0134` (`0.987×`) | `+0.1978` (`1.219×`) | `7.93` / `85s` |
| `exaone4_1p2b` | **`GQA`** | (32,8,64) `G=4` | `2/2` | `2/2` (`CG`) | `+0.2321` (`1.261×`) | `-0.0058` (`0.994×`) | `+0.2266` (`1.254×`) | `8.22` / `86s` |
| `falcon3_1b_it` | **`GQA`** | (8,4,256) `G=2` | `4/2` | `2/2` (`CG`) | `+0.1578` (`1.171×`) | `+0.0018` (`1.002×`) | `+0.0120` (`1.012×`) | `7.28` / `98s` |
| `fox1_1p6b_it` | **`GQA`** | (16,4,128) `G=4` | `2/2` | `2/2` (`CG`) | `+0.2623` (`1.300×`) | `-0.1666` (`0.847×`) | `+0.2659` (`1.305×`) | `8.40` / `111s` |
| `gemma2_2b_elm` | **`GQA`** | (8,4,256) `G=2` | `4/2` | `4/2` (`CG`) | `+0.1675` (`1.182×`) | `-0.0662` (`0.936×`) | `+0.0146` (`1.015×`) | `5.36` / `151s` |
| `glm_edge_4b_c` | **`GQA`** | (24,6,128) `G=4` | `2/2` | `2/4` (`CG`) | `+0.1333` (`1.143×`) | `-0.0611` (`0.941×`) | `+0.1303` (`1.139×`) | `8.62` / `195s` |
| `hermes3_l32_3b` | **`GQA`** | (24,8,128) `G=3` | `2/2` | `2/2` (`CG`) | `+0.3245` (`1.383×`) | `+0.0052` (`1.005×`) | `+0.3180` (`1.374×`) | `13.82` / `170s` |
| `hymt2_1p8b` | **`GQA`** | (16,4,128) `G=4` | `2/2` | `2/2` (`CG`) | `+0.2544` (`1.290×`) | `-0.0025` (`0.997×`) | `+0.2583` (`1.295×`) | `10.55` / `130s` |
| `kanana2_3b_it` | **`GQA`** | (32,8,128) `G=4` | `2/2` | `2/2` (`CG`) | `+0.1197` (`1.127×`) | `-0.0032` (`0.997×`) | `+0.1197` (`1.127×`) | `6.52` / `213s` |
| `midm2_mini_it` | **`GQA`** | (32,8,128) `G=4` | `2/2` | `2/2` (`CG`) | `+0.1309` (`1.140×`) | `-0.0073` (`0.993×`) | `+0.1259` (`1.134×`) | `5.19` / `128s` |
| `minicpm5_2b_b` | **`GQA`** | (16,2,128) `G=8` | `2/2` | `2/2` (`CG`) | `+0.1649` (`1.179×`) | `+0.0004` (`1.000×`) | `+0.1666` (`1.181×`) | `4.89` / `147s` |
| `pleias_3b_prev` | **`GQA`** | (32,8,96) `G=4` | `4/2` | `4/2` (`CG`) | `+0.8353` (`2.306×`) | `+0.0292` (`1.030×`) | `+0.8312` (`2.296×`) | `6.29` / `242s` |
| `sarvam_1_2b` | **`GQA`** | (16,8,128) `G=2` | `2/2` | `2/2` (`CG`) | `+0.2159` (`1.241×`) | `-0.0117` (`0.988×`) | `+0.2198` (`1.246×`) | `5.23` / `138s` |
| `starcoder2_3b` | **`GQA`** | (24,2,128) `G=12` | `2/2` | `2/2` (`CG`) | `+0.1784` (`1.195×`) | `+0.0014` (`1.001×`) | `+0.1675` (`1.182×`) | `5.79` / `187s` |
| `ds_coder_1p3b_it` | **`MHA`** | (16,16,128) `G=1` | `2/2` | `2/4` (`CG`) | `-0.1834` (`0.832×`) | `-0.0497` (`0.952×`) | `-0.1823` (`0.833×`) | `7.06` / `71s` |
| `llmjp3_3p7b_it` | **`MHA`** | (24,24,128) `G=1` | `2/2` | `2/4` (`CG`) | `-0.2210` (`0.802×`) | `-0.0325` (`0.968×`) | `-0.2401` (`0.787×`) | `8.60` / `229s` |
| `mellum_4b_py` | **`MHA`** | (24,24,128) `G=1` | `2/4` | `8/8` (`CG`) | `-0.2287` (`0.796×`) | `-0.0751` (`0.928×`) | `-0.2354` (`0.790×`) | `9.15` / `219s` |
| `olmo2_1b_it` | **`MHA`** | (16,16,128) `G=1` | `2/2` | `2/2` (`CG`) | `-0.1767` (`0.838×`) | `-0.0368` (`0.964×`) | `-0.1663` (`0.847×`) | `7.62` / `94s` |
| `sailor_1p8b_c` | **`MHA`** | (16,16,128) `G=1` | `2/2` | `2/8` (`CG`) | `-0.1572` (`0.855×`) | `-0.0412` (`0.960×`) | `-0.1644` (`0.848×`) | `7.98` / `124s` |
| `salamandra_2b_it` | **`MHA`** | (16,16,128) `G=1` | `2/2` | `2/2` (`CG`) | `-0.1909` (`0.826×`) | `-0.0330` (`0.968×`) | `-0.1837` (`0.832×`) | `5.09` / `176s` |
| `smollm2_1p7b_it` | **`MHA`** | (32,32,64) `G=1` | `2/2` | `2/2` (`CG`) | `-0.1070` (`0.898×`) | `-0.0338` (`0.967×`) | `-0.1117` (`0.894×`) | `4.08` / `100s` |
| `stablelm2_1p6b_c` | **`MHA`** | (32,32,64) `G=1` | `2/2` | `2/2` (`CG`) | `-0.0976` (`0.907×`) | `-0.0412` (`0.960×`) | `-0.1042` (`0.901×`) | `3.96` / `161s` |

*Table 1 Footnote:* `log` = natural log (base *e*) of `V11/FP16` latency ratio (`< 0` means `V11` faster). `*` `H3` compares `#34`'s locked `V11` warp (`nw=2` except `nw=4` on `pleias` `hd=96` & `nw=8` on `danube3` `hd=120`) against `#33`'s `FP16_nw2rule` (`nw=2` for `hd<=128`, `nw=4` for `hd=256`).

---

## 3. Primary Full-Rank-3 Confirmatory `Holm(3)` Verdicts

### Table 2. Locked `I_3` `Holm(3)` (`all_OK`, `G = 24`, Exact `2^24` Two-Sided Sign-Flip, `S=32`, Matched CUDA Graph)

| Endpoint (`C=I_3`, `α_FWER=0.05`) | `G` | Mean `ln` | Geomean | Med (`SD`, `dz`) | `+/−/0` (sign `p`) | Exact `2^24` `p_2s` | **`p_Holm(3)`** / `p_Bonf` | `BCa 95% CI` | `LOLO` | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`H1`**: Iso `K=8192` held-out `V11_bestnw / FP16_bestnw` | `24` | `+0.103275` | **`1.1088×`** | `+0.1614` (`0.2413`, `dz=+0.43`) | 16/8/0 (`0.151590`) | `0.041511` (`696432/16777216`) | **`0.083021`** / `0.124532` | `[+0.0198, +0.2091]` | `8/24` | **`NS`** |
| **`H2`**: E2E-16 `K=2048` held-out `V11_bestnw / FP16_bestnw` | `24` | `-0.026382` | **`0.9740×`** | `-0.0138` (`0.0403`, `dz=-0.65`) | 6/18/0 (`0.022656`) | `9.62e-04` (`16142/16777216`) | **`0.002886`** / `0.002886` | `[-0.0468, -0.0136]` | `24/24` | **`REJECT_FASTER`** |
| **`H3`**: Iso `K=8192` `#34 V11 / #33 FP16_nw2rule` | `24` | `+0.104117` | **`1.1097×`** | `+0.1281` (`0.2648`, `dz=+0.39`) | 16/8/0 (`0.151590`) | `0.063837` (`1071010/16777216`) | **`0.083021`** / `0.191512` | `[+0.0132, +0.2237]` | `7/24` | **`NS`** |

*Table 2 Note:* Sorted `Holm(3)` step-down (higher-precision operands): `H2` rank-1 (`3×0.000962138 ≈ 0.002886`), `H1` rank-2 (`2×0.041510582 ≈ 0.083021`), `H3` rank-3 (×1: `max(prior_Holm=0.083021164, 1×0.063837171=0.063837171) ≈ 0.083021` by monotonicity). Exact `2^24` sign-flip assumes independence and null sign-flip symmetry across the `24` models (potential cross-lineage dependence and sequential UUID reuse on `sailor_1p8b_c`/`fox1_1p6b_it` remain uncorrected; `H1` and `H3` also share overlapping `FP16` observations, so Holm(3) stays valid under arbitrary dependence but the two NS results are not independent replications). `LOLO` = count of leave-one-**model**-out (`23`-model) subsets retaining exact `p_2s <= 0.05` (not a lineage-dependence correction). Unadjusted `BCa 95% CI`s (`H1: [+0.0198, +0.2091]`, `H2: [-0.0468, -0.0136]`, `H3: [+0.0132, +0.2237]`) are *not* inversions of the exact sign-flip test and are unadjusted for `m=3` multiplicity, so an unadjusted `BCa` interval can exclude `0` while `p_2s` (`H3: 0.063837`) or `p_Holm(3)` (`H1: 0.083021`) fails to reject. Exact Wilcoxon `p`: `H1=0.042489`, `H2=6.50e-04`, `H3=0.069102`. Reverse-fold held-out sensitivity (`eval -> select`): `H1 = +0.09823` (`1.1032×`, `p_2s=0.055963`), `H2 = -0.01866` (`0.9815×`, `p_2s=0.003941`).

- **Stratified Secondary Diagnostics (outside `I_3`; note `MHA` is confounded with `head_dim`, `6/8` have `hd=128`, and lineage):**
  - **`GQA` (`n=16`):** `H1 = +0.24007` (**`1.2713×`**, `0/16` faster, `p_2s=3.05e-05`), `H2 = -0.01812` (**`0.9820×`**, `10/16` faster), `H3 = +0.24294` (**`1.2750×`**, `0/16` faster).
  - **`MHA` (`n=8`):** `H1 = -0.17031` (**`0.8434×`**, `8/8` faster, `p_2s=0.007812`), `H2 = -0.04290` (**`0.9580×`**, `8/8`), `H3 = -0.17354` (**`0.8407×`**, `8/8`).
  - **Held-out `V11 / V01` (`Q_TILE` packing under matched `best_nw`, `K=8192`):** pooled `-0.02359` (`0.9767×`, `p_2s=0.135147`), `GQA = -0.03714` (`0.9635×`, `p_2s=0.112885`), `MHA = +0.00351` (`p_2s=0.343750`).

---

## 4. Separate `MHA` `AB/BA` Counterbalanced Equivalence Gate (`TOST ±0.002` log)

- **Cohort-level results (`n = 8`, `16` randomized superblocks/model, `throttled blocks = 8`, `PTX identical (V11 == V01) = 8/8`):**
  - **Pure null `(V11_a, V11_b)`:** mean balanced bias **`-0.0016831`**, `90% BCa = [-0.016797, 0.015159]` (CI-half-width `0.0160` = `8.0×` margin), per-model TOST pass `0/8`, cohort TOST **`False`**.
  - **Cross-kernel `(V11, V01)`:** mean balanced bias **`-0.0024433`**, mean order effect `(first−second) = +0.0454865`, `90% BCa = [-0.020911, 0.015762]` (CI-half-width `0.0183` = `9.2×` margin), exact `2^8` `p_2s = 0.843750`, per-model TOST pass `0/8`, cohort TOST **`False`**.

### Table 3. Per-Model `MHA` `AB/BA` Balanced Bias, Null/Cross Order Effects & `PTX` Hash Identity

| Model | Null `(V11_a, V11_b)` (`90% CI`, `TOST`) | Cross `(V11, V01)` (`90% CI`, `TOST`) | Null order (`+0.0328..+0.0882`) | Cross order (`+0.0228..+0.0833`) | `PTX==` | Throttled |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `ds_coder_1p3b_it` (`hd=128`) | `+0.000669` (`[-0.04203, +0.04143]`, `False`) | `+0.037600` (`[+0.00704, +0.06614]`, `False`) | `+0.050790` | `+0.043633` | `True` | `0` |
| `llmjp3_3p7b_it` (`hd=128`) | `-0.008344` (`[-0.02668, +0.00967]`, `False`) | `-0.006253` (`[-0.02168, +0.00940]`, `False`) | `+0.032823` | `+0.032461` | `True` | `2` |
| `mellum_4b_py` (`hd=128`) | `-0.042054` (`[-0.05914, -0.02481]`, `False`) | `-0.014437` (`[-0.03661, +0.00635]`, `False`) | `+0.046424` | `+0.040966` | `True` | `2` |
| `olmo2_1b_it` (`hd=128`) | `-0.000058` (`[-0.03966, +0.03782]`, `False`) | `-0.019647` (`[-0.04206, +0.00345]`, `False`) | `+0.088234` | `+0.039491` | `True` | `0` |
| `sailor_1p8b_c` (`hd=128`) | `-0.034857` (`[-0.06764, -0.00045]`, `False`) | `+0.039863` (`[-0.00906, +0.09859]`, `False`) | `+0.082625` | `+0.083343` | `True` | `0` |
| `salamandra_2b_it` (`hd=128`) | `+0.031454` (`[-0.00194, +0.06437]`, `False`) | `+0.026285` (`[-0.00369, +0.05979]`, `False`) | `+0.075813` | `+0.052923` | `True` | `0` |
| `smollm2_1p7b_it` (`hd=64`) | `-0.004411` (`[-0.03722, +0.02935]`, `False`) | `-0.051872` (`[-0.06973, -0.03405]`, `False`) | `+0.061240` | `+0.048239` | `True` | `2` |
| `stablelm2_1p6b_c` (`hd=64`) | `+0.044136` (`[-0.01169, +0.10234]`, `False`) | `-0.031084` (`[-0.08331, +0.01949]`, `False`) | `+0.064568` | `+0.022835` | `True` | `2` |

---

## 5. `1× vs 10×` Graph-Replay Gap & Non-Pow2 `head_dim` Diagnostics (Exploratory)

### Table 4. Cross-Model `1×` vs `10×` Back-to-Back Graph Replay Decomposition (`K=8192, S=32`, Affine `t_n = a + nb`, Marginal Medians `μs`)

| Arm | `t_1` med `μs` | Est. Incremental Cost `(t_10−t_1)/9` med `μs` (mean `μs`) | Intercept `(10t_1−t_10)/9` med `μs` (mean `μs`) |
| :--- | :---: | :---: | :---: |
| `V11` | `212.04` | **`203.70`** (`222.96`) | `9.01` (`10.56`) |
| `V01` | `221.78` | **`211.92`** (`238.47`) | `10.58` (`10.55`) |
| `V00` | `365.86` | **`354.77`** (`350.17`) | `9.98` (`6.45`) |
| `FP16_p33` | `203.72` | **`193.35`** (`220.55`) | `10.05` (`10.67`) |
| `EMPTY` | `14.53` | **`1.79`** (`1.95`) | `12.75` (`13.57`) |

*Table 4 Note:* Columns display **marginal medians** across the `24` models independently (under the two-point affine model `t_n = a + nb`, which cannot test linearity), so `med(t_1) − med(incremental)` need not equal `med(intercept)` for any arm (e.g., `V11`: `212.04 − 203.70 = 8.34` vs marginal median intercept `9.01 μs`). Separate-pass `torch.profiler` device kernel `μs` (profiling disabled in timed runs): `V11` mean/med `168.17 / 127.2 μs`, `FP16_p33` `195.53 / 148.39 μs`, `FP16_best` `194.21 / 146.05 μs`, `V11_best` `156.38 / 125.85 μs`, `V00` `250.94 / 231.9 μs`.

### Table 4b. Three-Panel `G`-Stratified `V11 / FP16_SplitK` Ratio (Descriptive; Note Arm-Pair Difference!)

| Group Stratum | `n` | `1×` Graph `V11_best / FP16_best` (`neg/n`) | `10×` Steady `V11_p34 / FP16_p33` (`neg/n`) | `torch.profiler` `V11_best / FP16_best` (`neg/n`) |
| :--- | :---: | :---: | :---: | :---: |
| `G = 1` (`MHA`) | `8` | `0.8434×` (`8/8`) | `0.6439×` (`8/8`) | **`0.4595×`** (`8/8`) |
| `G = 2` | `4` | `1.2062×` (`0/4`) | `0.9908×` (`2/4`) | **`0.8383×`** (`4/4`) |
| `G >= 3` | `12` | `1.2938×` (`0/12`) | `1.3261×` (`0/12`) | **`1.2406×`** (`0/12`) |
| `G >= 2` (`GQA`) | `16` | `1.2713×` (`0/16`) | `1.2329×` (`2/16`) | **`1.1248×`** (`4/16`) |

*Table 4b Note:* `1×` Graph and `torch.profiler` compare `V11_best / FP16_best`, whereas `10×` Steady compares `V11_p34 / FP16_p33` (descriptive only). Notably, `G=2` reverses sign between separate-pass `torch.profiler` (`0.8383×`, `4/4` faster) and `1×` Graph (`1.2062×`, `0/4` faster); this method discrepancy remains unexplained. We refrain from asserting an unmeasured microarchitectural cause for the residual `steady − profiler` gap or `G≥3` penalty.

### Outlier Focus (`pleias_3b_prev` `hd=96` & `danube3_4b_b` `hd=120`)
- **`pleias_3b_prev` (`hd=96, G=4, Q_TILE=2`):** `Iso K=8192` medians (ms): `V11_nw4=0.67395`, `V11_nw8=1.14326`, `FP16_nw2=0.29354`, `FP16_nw4=0.41934`, `FP16_nw8=0.6799`, `V00=0.90838`. Note descriptive median ratio `ln(V11_nw4/FP16_nw2) = +0.8311` vs held-out eval-block `H1 = +0.835341` (different estimator subsets). `E2E-16 K=2048` `log(V11_nw4 / FP16_nw)`: `{"2": 0.025899, "4": 0.009194, "8": -0.011179}`.
- **`danube3_4b_b` (`hd=120, G=4, Q_TILE=2`):** Pre-DOI census discovered **`FP16_SplitK hd=120 nw=4 TILE_N=32` spills `2` regs (`n_regs=168`)** — excluded from confirmatory `H1/H2`! `Iso K=8192` medians (ms): `V11_nw4=1.27757`, `V11_nw8=1.86795`, `FP16_nw2=0.98886`, `FP16_nw8=1.31419`, `V00=0.81386` (explaining `H1` held-out `V11_nw4/FP16_nw2 = +0.256808` [descriptive median `ln=+0.2562`] vs `#34`'s locked `H3` `V11_nw8/FP16_nw2 = +0.636041` [median `ln=+0.6360`]). `E2E-16 K=2048` diagnostic `log(V11_nw8 / FP16_nw)` (note held-out `H2` selected `V11_nw4`): `{"2": 0.072263, "8": 0.040993}`.

### Table 5. Best `0`-Spill Config per Arm in Exploratory `TILE_N × nw × Q_TILE × S` Diagnostic (`K=8192`; `5/24` Selected Models)

| Model | Arm | Best `0`-spill config | Graph `ms` | Profiler `dev_us` | `n_regs` (`sp`) | Grid CTAs (waves/40SM) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `apertus11_1p5b_it` (`hd=64, G=4`) | `V11` | `TN=32, nw=2, S=32, Q=2` | **`0.2553`** | `243.17` | `128` (`sp=0`) | `512` (`12.8` wv) |
| `apertus11_1p5b_it` (`hd=64, G=4`) | `V01` | `TN=16, nw=2, S=16, Q=1` | **`0.1814`** | `172.46` | `96` (`sp=0`) | `512` (`12.8` wv) |
| `apertus11_1p5b_it` (`hd=64, G=4`) | `FP16_SplitK` | `TN=16, nw=2, S=16, Q=1` | **`0.1419`** | `131.31` | `62` (`sp=0`) | `512` (`12.8` wv) |
| `danube3_4b_b` (`hd=120, G=4`) | `V11` | `TN=16, nw=4, S=32, Q=2` | **`1.2235`** | `1211.67` | `168` (`sp=0`) | `512` (`12.8` wv) |
| `danube3_4b_b` (`hd=120, G=4`) | `V01` | `TN=16, nw=4, S=32, Q=1` | **`1.3739`** | `1370.42` | `128` (`sp=0`) | `1024` (`25.6` wv) |
| `danube3_4b_b` (`hd=120, G=4`) | `FP16_SplitK` | `TN=16, nw=2, S=16, Q=1` | **`0.3340`** | `318.29` | `114` (`sp=0`) | `512` (`12.8` wv) |
| `kanana2_3b_it` (`hd=128, G=4`) | `V11` | `TN=32, nw=2, S=32, Q=2` | **`0.3944`** | `367.9` | `242` (`sp=0`) | `512` (`12.8` wv) |
| `kanana2_3b_it` (`hd=128, G=4`) | `V01` | `TN=16, nw=2, S=16, Q=1` | **`0.2071`** | `196.91` | `123` (`sp=0`) | `512` (`12.8` wv) |
| `kanana2_3b_it` (`hd=128, G=4`) | `FP16_SplitK` | `TN=16, nw=2, S=16, Q=1` | **`0.1697`** | `159.91` | `72` (`sp=0`) | `512` (`12.8` wv) |
| `pleias_3b_prev` (`hd=96, G=4`) | `V11` | `TN=16, nw=2, S=32, Q=2` | **`0.6136`** | `597.42` | `255` (`sp=0`) | `512` (`12.8` wv) |
| `pleias_3b_prev` (`hd=96, G=4`) | `V01` | `TN=16, nw=2, S=16, Q=1` | **`0.3253`** | `313.63` | `255` (`sp=0`) | `512` (`12.8` wv) |
| `pleias_3b_prev` (`hd=96, G=4`) | `FP16_SplitK` | `TN=16, nw=2, S=16, Q=1` | **`0.1574`** | `148.4` | `72` (`sp=0`) | `512` (`12.8` wv) |
| `olmo2_1b_it` (`hd=128, G=1`) | `V01` | `TN=16, nw=2, S=16, Q=1` | **`0.2412`** | `230.25` | `123` (`sp=0`) | `256` (`6.4` wv) |
| `olmo2_1b_it` (`hd=128, G=1`) | `FP16_SplitK` | `TN=16, nw=2, S=32, Q=1` | **`0.2809`** | `269.93` | `72` (`sp=0`) | `512` (`12.8` wv) |

*Table 5 Reconciliation Note:* Diagnostic selection (exploratory subset of `5/24` checkpoints: `apertus11_1p5b_it`, `danube3_4b_b`, `kanana2_3b_it`, `pleias_3b_prev`, `olmo2_1b_it`) covers the two non-pow2 `head_dim` outliers (`96, 120`) and three reference checkpoints spanning `hd ∈ {64, 96, 120, 128}` (specifically `hd = 64, 128`, including `1` `MHA` checkpoint; **no `hd=256` diagnostic model is included**). Confirmatory `Block A` (`H1/H3`) locked eligibility strictly at each model's **default `TILE_N`** (`32` for `hd<=128`, `16` for `hd=256`) and **`S=32`**. Exploratory `Block D` (separate `8`-rep capture) sweeps `TILE_N ∈ {16, 32} × S ∈ {16, 32}`: lowering `TILE_N` to `16` unlocks `0`-spill `nw=2` (`n_regs=255`, *compiler-version-fragile register cap under `triton 3.8.0`*) on `pleias_3b_prev` `V11`, and for `danube3` `FP16_SplitK`, changing **both `TILE_N` (`32→16`) and `S` (`32→16`)** yields a **`2.961×` speedup (`66.2%` lower latency**: `0.3340 ms` vs `TN=32, S=32 = 0.98886 ms`; not attributable solely to `TILE_N`). On `olmo2_1b_it` (`G=1`), `Q_TILE=2` is omitted because `V11 == V01` (`Q_TILE=1`).

---

## 6. Limitations, Honest Null Disclosures & Reproducibility

1. **Mitigating In-Sample Warp-Selection Optimism (Default `TILE_N` Scope):** `H1/H2` select `best_nw` on `8` randomized `select` blocks and score exclusively on `8` disjoint `eval` blocks (tie-break smaller `nw`). Disjoint scoring reduces selection bias but does not eliminate temporal hardware drift. Because eligibility was locked at default `TILE_N=32` (`hd<=128`), `hd=120` (`danube3_4b_b`) had asymmetric eligible sets (`V11={4,8}`, `FP16={2,8}`) and `pleias_3b_prev` excluded `TN=16, nw=2` (Table 5).
2. **Scope of `H1–H3`, Independence & Precision of `TOST ±0.002`:** Single-GPU `Tesla T4 (sm_75)`, `batch=1`, matched CUDA-Graph `S=32`. Exact `2^24` sign-flip assumes independence across models (`sailor`/`fox1` reused one UUID sequentially; `LOLO` is leave-one-model-out, not a lineage adjustment). `TOST ±0.002` log **did not establish equivalence** (insufficient observed precision relative to the tight pre-registered `±0.002` margin; `90% BCa` CI half-widths `0.0160` / `0.0183` are `8.0×`/`9.2×` the margin, and uncancelled order effects average `~23–31×` the margin; per-model `|null bias|` up to `0.0441`; Null order `+0.0328..+0.0882`, Cross order `+0.0228..+0.0833`).
3. **Carry-Over Fidelity Verification:** Full `24`-prompt `Equal-Byte K=2048 KL_full` was executed in `#34` (`-0.323537` nats, `24/24` neg); `#35` re-verifies `tol=0` backing bytes, `uint16` inverse-transpose parity, and `max_abs_err <= 2.5e-2` vs FP32 eager reference inside every shard.
4. **Pure-NumPy Post-Hoc Verifier:** `scripts/verify_paper35_numbers.py` (*post-hoc* verification script, not inside the pre-reg manifest; archived in the Zenodo Preprint `#35` bundle & `https://github.com/a-rk-on/omri`, `0` GPU, `0` internet) independently checks pre-reg ordering, SHAs, disjoint `select`/`eval` splits, `0` confirmatory spills, and exact `2^24` sign-flip + `Holm(3)`.
5. **Self-Deposited Preprint Notice:** This CERN Zenodo preprint has **not** undergone external academic journal or conference peer review. All code (`Apache-2.0`), empirical datasets, pre-registration receipts, and internal consilium reviews (`CC-BY-4.0`) are openly archived.

# OMRI Preprint #34 (`OMRI-INT4-GQA-FUSED-8K`): Matched-CUDA-Graph Coalesced `K` Layout, Factorized `QK`, Single-Pass `V` & GQA-Grouped INT4 Split-K Decode on Tesla T4 (`OMRI v1.3.4`)

**Author:** Mike Mantush (ORCID: [`0009-0004-8539-6661`](https://orcid.org/0009-0004-8539-6661)), Arkon Research  
**Software & Target Release:** `OMRI v1.3.4` (frozen `OMRI v1.3.3` [`10.5281/zenodo.25822503`](https://doi.org/10.5281/zenodo.25822503) + untouched frozen `#33` `ragged_int4_splitk_mri.py` [`SHA-256: d1f6720607cdcee544561c949bed9b6526fcd508c6e403cb88b90f7e91fa863c`] + pre-registered `omri/instruments/int4_gqa_fused_decode_mri.py` [`SHA-256: d27e818ed8e21b5abcac28218b71708dfd95b8b1b0c9e53ce828793cb9543be0`]; `Apache-2.0` software, `CC-BY-4.0` paper/data)  
**External Pre-Registration DOI (Published *Strictly Before* Any `#34` LLM GPU Forward Pass; Pre-DOI Synthetic Random-Tensor Verification Exempt):** [`10.5281/zenodo.25832031`](https://doi.org/10.5281/zenodo.25832031) (Concept [`10.5281/zenodo.25832030`](https://doi.org/10.5281/zenodo.25832030), UTC **`2026-12-31T11:18:55Z`**, `prespec SHA-256: b1a6b708ad5e20033c7f3782a0b2fc8ca5dd50e38eed29b38db67369f8036f70`, internal `design_consilium`: `9/9 OK`, vote `{'A': 9}`, **`prereg_timestamp_violations = 0`**, first shard launch **`2026-12-31T11:49:13Z` [`+1818 s` post-DOI]**, last launch `2026-12-31T12:31:24Z`)  
**Parent Studies:** Direct causal follow-up to Preprint `#33` (`OMRI-RAGGED-INT4-SPLITK-8K`, [`10.5281/zenodo.25822548`](https://doi.org/10.5281/zenodo.25822548); pre-reg [`10.5281/zenodo.25809392`](https://doi.org/10.5281/zenodo.25809392), where `KIVI_Q00` achieved `24/24` Equal-Byte KL gain `-0.323610` nats but ran slower than FP16 Split-K on `23/24` E2E and `15/16` GQA isolated `K=8192` checks), `#25` (`10.5281/zenodo.25673298`), `#26` (`10.5281/zenodo.25680401`), and `#32` (`10.5281/zenodo.25775789`).  
**Motto:** *`Science ≈ Result(Criticism) | Honesty, Reproducibility, Openness`*

> **Publication Status Disclosure:** Self-deposited CERN Zenodo scientific preprint; **not** peer-reviewed by an academic journal or conference. *(The 9–0 Design Consilium is an internal pre-registration review, not independent external peer review.)* **`24/24` checkpoints completed `OK` (`16 GQA + 8 MHA`, `0` OOMs/exclusions, `24/24` unique `bank4k_sha256`, `bank4k == #33` verified `24/24`, peak VRAM `2.94–10.57 GiB`, elapsed `179.7–526.0 s`)** across `24` distinct ephemeral free-tier Google Colab **single-GPU Tesla T4 (`sm_75`, `14.56 GiB`, `0 B` model-weight CPU offload, `trust_remote_code = False`)** sessions (`torch 2.14.1+cu130`, `CUDA 13.0`, `triton 3.8.0`, `transformers 5.20.2`, **`1` shared `pip_freeze_lines_sha256`**, LF-only `pip_freeze.txt` `SHA-256: b1834a9fda85e587...`).
>
> **Headline Verdict (`all_OK`, `G = 24`, exact `2^G` two-sided sign-flip, `C = I_3`, `α_FWER = 0.05`, matched CUDA-Graph `S=32`):** **All three locked `Holm(3)` endpoints reject below `1.0×` — strongly on `H2`/`H3`, and borderline/`MHA`-driven on `H1`** *(note: speedups vs `FP16_SplitK` depend on **`K` and CUDA-Graph dispatch** — under eager dispatch, iso-`K=2048` is slower on `23/24` [`p_2s = 3.58e-07`], E2E-16 is slower on `20/24` [sign `p=0.001544`, Wilcoxon `p=0.003901`, **exact sign-flip `mean=+0.02183, p=0.642786` NS**], iso-`K=4096` is `1.0461×` [`13/24` faster, NS], and iso-`K=8192` is `0.9779×` [`17/24` faster, NS]!)*:
> - **`H1` (Iso `K=8192` Graph `V11 / FP16_SplitK` — weakest of the 3, `MHA`-driven):** mean **`-0.100193`** = **`0.9047×`** (`17/24` faster, **`p_Holm = 0.032255`**, Wilcoxon `p = 0.026928` concurs, `LOLO = 18/24`, unweighted sign **`p = 0.063915` NS**, `p_Bonf = 0.096766` NS: **`MHA 8/8` faster [`0.7836×`, `p=0.007812`]**, **`GQA 9/16` faster [`0.9721×`, `p=0.615265` NS]**).
> - **`H2` (E2E-16 `K=2048` Graph `V11 / FP16_SplitK`):** mean **`-0.046755`** = **`0.9543×`** (`23/24` faster, median `-0.0256` = `0.9747×`, post-hoc leave-`pleias_3b_prev`-out mean `-0.03275` = `0.9678×`, `22/23` faster, **`p_Holm = 1.07e-06`**, `LOLO = 24/24`, `graph_capture_ok = 24/24`).
> - **`H3` (Iso `K=8192` Graph `V11 / V00` `#33`):** mean **`-0.490805`** = **`0.6121×`** (`23/24` faster; sole regression: `danube3_4b_b` `hd=120, nw=8` `+0.8073`, **`p_Holm = 8.82e-06`**, `LOLO = 24/24`; secondary pre-registered `MHA` non-inferiority vs frozen `V00` — not `FP16_SplitK`: **`True`**).
> - **Storage, Transpose & Fidelity Summary:** **`0` `tol=0` backing-byte mismatches**, **`0` `K`-transpose invertibility mismatches**, **`max_spills = 0`**, and `K=2048` Equal-Byte `KL_full` advantage retained at **`-0.323537` nats** (`24/24` negative; leave-`hymt2`-out `-0.242500` vs `#33`'s `-0.323610`; small drift consistent with FP reassociation: `ΔKL(V11−V00) = +0.000147`, `15/9/0`, `BCa = [+0.000030, +0.000385]` — do not read as rejecting the null given NS exact sign-flip `p_2s = 0.087868` and sign `p = 0.307456`, `max |ΔKL| = 0.001630`).

---

## Abstract

Preprint `#33` (`10.5281/zenodo.25822548`) demonstrated that zero-materialization flat-packed ragged `uint8` INT4 (`KIVI_Q00`) beat byte-matched FP16 Ada-KV eviction on `24/24` checkpoints (`-0.323610` nats), yet ran slower than `FP16 Split-K` on `23/24` end-to-end (`1.0736×`) and `15/16` GQA isolated `K=8192` benchmarks (`1.2874×` pooled). Here we isolate and test coalesced layout, algebraic dequantization, GQA grouping, and CUDA-Graph dispatch inside a companion module (`omri/instruments/int4_gqa_fused_decode_mri.py`, `SHA-256: d27e818ed8e21b5a...`) while keeping `#33`'s `ragged_int4_splitk_mri.py` (`d1f6720607cdcee5...`) **100% byte-identical** as the in-process `V00` control.

Our pre-registered `v2b` kernel family introduces: (i) a **bit-exact invertible coalesced `K` block layout `[n_blks, 16, D]`** (`tol=0` bytes, `uint16`-identical transpose), (ii) **algebraically factorized `QK` dot product** ($\sum (\mathrm{nib}\cdot s + m) q = \sum \mathrm{nib}\cdot (q\cdot s) + \sum q\cdot m$, applying `k_sc`/`k_mn` once per 32-token block instead of per token), (iii) **single-pass coalesced `V` loads with `tl.join(qk_e, qk_o)`** (`TILE_N=32` for `BLOCK_D≤128`, `16` for `≥256`), (iv) **occupancy-aware GQA query tiling (`Q_TILE=2` for `G≥2`, `1` for `G=1`; `num_warps=2` for pow2 `hd≤128`, `8` for `hd=120`, `4` otherwise; fixed `S=32`, `0` spills across all `42/42` locked synthetic `(hd, G)` cells)**, and (v) a **matched CUDA-Graph harness** applied symmetrically to every arm (`V00`, `V10`, `V01`, `V11`, `Q10`, and `FP16_SplitK`; note `FP16_SplitK` uses `num_warps=4/8` per pre-registration vs `#25/#33`'s `2/4` — cross-study comparisons are descriptive only).

Pre-registered at CERN Zenodo [`10.5281/zenodo.25832031`](https://doi.org/10.5281/zenodo.25832031) strictly before any `#34` LLM GPU pass (`0` timestamp violations, `0` OOMs/exclusions), all three locked `I_3` `Holm(3)` endpoints reject below `1.0×` under matched CUDA Graphs (`G=24`, exact `2^24` sign-flip under independence and null sign-flip symmetry across models — noting potential cross-lineage dependence): `H2` E2E-16 `K=2048` **`0.9543×`** (`p_Holm=1.07e-06`, `23/24` faster, median `0.9747×`), `H3` isolated `K=8192` vs frozen `#33` `V00` **`0.6121×`** (`p_Holm=8.82e-06`, `23/24` faster), and — weakest of the three, `MHA`-driven — `H1` isolated `K=8192` vs matched `FP16_SplitK` **`0.9047×`** (survives locked exact sign-flip + `Holm(3)` `p_Holm=0.032255` with exact Wilcoxon `p=0.026928` concurring, but `p_Bonf=0.096766` and unweighted sign `p=0.063915` are NS, `LOLO=18/24`, `GQA` `0.9721×` NS, pooled `ρ(H1, G) = +0.6291` vs GQA-only `ρ = +0.1930`). Exploratory coherent `2×2` `log(median_event_ms_graph)` implementation contrasts show a strong sub-additive interaction (`+0.3045` log, `p_2s=9.06e-06`) across both marginal paths: `V01/V00 = 0.6291×` then `V11/V01 = 0.9711×` (`p_2s=0.114552`; `GQA`-only `0.9597×`, `10/16` faster; `MHA` identical-config ctrl `-0.00565`), or `V10/V00 = 0.7162×` (non-coalesced grouped-kernel impl. contrast) then `V11/V10 = 0.8530×`. Speedups vs `FP16_SplitK` depend on **`K` and CUDA-Graph dispatch** (`K=8192` harness interaction `-0.07788`, `p_2s=1.83e-04`; under eager dispatch, iso-`K=2048` is `23/24` slower, E2E-16 is `20/24` slower with NS sign-flip `p=0.642786`, while iso-`K=8192` eager is `17/24` faster / `0.9779×` NS). Equal-Byte `K=2048` fidelity advantage is retained (`-0.323537` nats, `24/24` negative, small drift consistent with FP reassociation `ΔKL(V11−V00) = +0.000147`, `BCa [+0.000030, +0.000385]`, sign-flip `p=0.087868` NS).

---

## 1. Architecture, Abandoned `v1` Draft & Pre-Registration Governance

- **Frozen Controls & Pre-Registration (`10.5281/zenodo.25832031`):**
  - Frozen `#33` `ragged_int4_splitk_mri.py`: `SHA-256: d1f6720607cdcee544561c949bed9b6526fcd508c6e403cb88b90f7e91fa863c` (`0` edits; executed in-process as `V00`).
  - Pre-registered `#34` `int4_gqa_fused_decode_mri.py`: `SHA-256: d27e818ed8e21b5abcac28218b71708dfd95b8b1b0c9e53ce828793cb9543be0` (`v2b` kernels, verified on-device inside every shard).
  - External pre-reg deposit (`6` files, UTC `2026-12-31T11:18:55Z`): `omri_paper34_prespec.json` (`b1a6b708ad5e20033c7f3782a0b2fc8ca5dd50e38eed29b38db67369f8036f70`), `omri_paper34_design_consilium.json` (`9–0` Candidate A), `omri_paper34_t4_synth_smoke.json` (`42/42` cells, `max_spills_global=0`), `omri_paper34_t4_kernel_diag.json`, `int4_gqa_fused_decode_mri.py`, and manifest.
- **Why Draft `v1` Was Abandoned Pre-DOI:** An initial synthetic draft (`TILE_N=16`, separate even/odd `V` loads, `Q_TILE=4` at `S=8` → `32 < 40` T4 SMs) ran `~2×` slower than `V00` and was discarded strictly pre-DOI. Pre-DOI `v2b` diagnostics (`omri_paper34_t4_kernel_diag.json`, `0` LLM weights) showed `S=32` beat `S=8/16` on `7/8` synthetic geometries and led to locking fixed `S=32` symmetrically across all `6` arms (`V00`, `V10`, `V01`, `V11`, `Q10`, `FP16_SplitK`), `Q_TILE ≤ 2` (`1` for `G=1`, `2` for `G≥2`), `TILE_N=32` (`BLOCK_D≤128`) / `16` (`≥256`), and `num_warps=2` (pow2 `hd≤128`), `8` (`hd=120`, eliminating the `4`-spill failure observed during pre-DOI `v2b` development at `nw=4` before locking `omri_paper34_t4_synth_smoke.json`, which passes `42/42` cells at `max_spills_global = 0`), or `4` (`hd∈{80,96,160,256}`).
- **Actual KV Reuse Factor Disclosure:** With grid `[h_kv, cdiv(G, Q_TILE), S]`, each CTA loads and dequantizes `K/V` once for `Q_TILE` query heads, so GQA dequantization passes drop from `G` to $\lceil G / Q_{\mathrm{TILE}}\rceil$ (e.g., `G=2 → 1` pass, `G=4 → 2` passes, `G=8 → 4` passes), NOT `1` pass for all `G`.
- **`FP16_SplitK` Baseline `num_warps` Disclosure:** Consistent with pre-registered `omri_paper34_t4_kernel_diag.json`, `#34`'s matched `FP16_SplitK` kernel uses `num_warps=4` (`hd≤128`) / `8` (`hd≥256`), whereas `#25/#33`'s `SplitKRaggedKVCache` used `num_warps=2` / `4`. Both are disclosed side-by-side in Table 3 / §4; cross-study comparisons to `#33` are strictly descriptive.
- **Prompt-Bank Hash Verification Note:** Runner field `bank4k_matches_p33` compared the 24-prompt #33/#34 bank SHA against prespec `bank4k_sha256_pre_doi` (the #32 36-prompt bank SHA). Exact recomputation against `omri_paper33_empirical.json` is recorded in `bank4k_matches_p33_verified_count`. Verified exact matches vs `#33`: **`24/24`** (`24/24` unique).
- **Provenance Digests (`SHA-256`):** `prespec=b1a6b708ad5e20033c7f3782a0b2fc8ca5dd50e38eed29b38db67369f8036f70` · `fleet=d902ef3579d3376e9cba3b25150ab465a11c4b7600036d322accfa80fac0b691` · `empirical=f10574883909ad0a067e74e6233e33f235e1e7ad2ebf04bb184c2632ed6f731b` · `sensitivity=5e64e07e85f059a361133908aa138866b639449f7daa9851c3edd1975f596978` · `verifier=65ef685a015bcebd3117fc7eb9f75bd872f1a8621d19b155d4b0503f6a4eac55` · `pip_freeze_lf=b1834a9fda85e5879a7832f7d8a388b1a797dad8137fe5c2330148a54816b5aa`

---

## 2. Cohort Results (`24/24` OK, `0` Exclusions/OOMs)

### Table 1. Per-Model Geometries, `v2b` Config, Primary `H1–H3`, `Iso-8K` Medians & Fidelity

| `family_id` (`model_id`) | Org / Grp | (`H_q`,`H_kv`,`D`,`L`) | `v2b` cfg | `H1` `Iso-8K` (`V11/FP16`) | `H2` `E2E-2K` (`V11/FP16`) | `H3` `Iso-8K` (`V11/V00`) | `8K` `V11/V00/FP16 ms` | `EqByte KL` (`ΔV11−V00`) | `VRAM GiB` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `apertus11_1p5b_it` (`swiss-ai/Apertus-v1.1-1.5B-Instruct`) | `SwissAI` / **`GQA`** | (32,8,64,16) `G=4` | `Q=2`, `p=2`, `nw=2` | `-0.1844` (`0.832×`) | `-0.0142` (`0.986×`, `CG`) | `-0.6452` (`0.525×`) | `0.254/0.485/0.306` | `-0.0314` (`+0.00003`) | `3.13` |
| `danube3_4b_b` (`h2oai/h2o-danube3-4b-base`) | `H2O_ai` / **`GQA`** | (32,8,120,24) `G=4` | `Q=2`, `p=2`, `nw=8` | `+0.3151` (`1.370×`) | `-0.2140` (`0.807×`, `CG`) | `+0.8073` (`2.242×`) | `0.851/0.380/0.623` | `-0.8892` (`+0.00005`) | `8.30` |
| `eurollm_1p7b_it` (`utter-project/EuroLLM-1.7B-Instruct-2512`) | `EuroLLM` / **`GQA`** | (16,8,128,24) `G=2` | `Q=2`, `p=1`, `nw=2` | `+0.0331` (`1.034×`) | `-0.0888` (`0.915×`, `CG`) | `-0.4333` (`0.648×`) | `0.255/0.393/0.248` | `-0.0309` (`+0.00000`) | `3.94` |
| `exaone4_1p2b` (`LGAI-EXAONE/EXAONE-4.0-1.2B`) | `LGAI` / **`GQA`** | (32,8,64,30) `G=4` | `Q=2`, `p=2`, `nw=2` | `-0.1733` (`0.841×`) | `-0.0036` (`0.996×`, `CG`) | `-0.6429` (`0.526×`) | `0.252/0.483/0.302` | `-0.6249` (`+0.00054`) | `2.94` |
| `falcon3_1b_it` (`tiiuae/Falcon3-1B-Instruct`) | `TII_UAE` / **`GQA`** | (8,4,256,18) `G=2` | `Q=2`, `p=1`, `nw=4` | `-0.3735` (`0.688×`) | `-0.0548` (`0.947×`, `CG`) | `-0.9116` (`0.402×`) | `0.277/0.691/0.404` | `-0.0973` (`+0.00003`) | `3.77` |
| `fox1_1p6b_it` (`tensoropera/Fox-1-1.6B-Instruct-v0.1`) | `TensorOpera` / **`GQA`** | (16,4,128,32) `G=4` | `Q=2`, `p=2`, `nw=2` | `+0.0345` (`1.035×`) | `-0.0294` (`0.971×`, `CG`) | `-0.4475` (`0.639×`) | `0.252/0.392/0.242` | `-0.0935` (`+0.00001`) | `3.69` |
| `gemma2_2b_elm` (`Efficient-Large-Model/gemma-2-2b-it`) | `NVIDIA_ELM` / **`GQA`** | (8,4,256,26) `G=2` | `Q=2`, `p=1`, `nw=4` | `-0.3771` (`0.686×`) | `-0.0076` (`0.992×`, `CG`) | `-0.9210` (`0.398×`) | `0.274/0.689/0.400` | `-0.0521` (`+0.00004`) | `5.79` |
| `glm_edge_4b_c` (`THUDM/glm-edge-4b-chat`) | `ZhipuAI` / **`GQA`** | (24,6,128,40) `G=4` | `Q=2`, `p=2`, `nw=2` | `-0.0706` (`0.932×`) | `-0.0075` (`0.993×`, `CG`) | `-0.5777` (`0.561×`) | `0.311/0.559/0.340` | `-0.1181` (`-0.00005`) | `9.15` |
| `hermes3_l32_3b` (`NousResearch/Hermes-3-Llama-3.2-3B`) | `NousResearch` / **`GQA`** | (24,8,128,28) `G=3` | `Q=2`, `p=2`, `nw=2` | `+0.0864` (`1.090×`) | `+0.0056` (`1.006×`, `CG`) | `-0.4064` (`0.666×`) | `0.344/0.508/0.315` | `-0.0513` (`-0.00001`) | `7.00` |
| `hymt2_1p8b` (`tencent/Hy-MT2-1.8B`) | `Tencent` / **`GQA`** | (16,4,128,32) `G=4` | `Q=2`, `p=2`, `nw=2` | `-0.0233` (`0.977×`) | `-0.0083` (`0.992×`, `CG`) | `-0.4357` (`0.647×`) | `0.255/0.396/0.246` | `-2.1874` (`-0.00029`) | `3.92` |
| `kanana2_3b_it` (`kakaocorp/kanana-2-3b-instruct`) | `Kakao` / **`GQA`** | (32,8,128,32) `G=4` | `Q=2`, `p=2`, `nw=2` | `-0.1220` (`0.885×`) | `-0.0102` (`0.990×`, `CG`) | `-0.6408` (`0.527×`) | `0.370/0.703/0.418` | `-0.4118` (`+0.00163`) | `7.10` |
| `midm2_mini_it` (`K-intelligence/Midm-2.0-Mini-Instruct`) | `KT_Corp` / **`GQA`** | (32,8,128,48) `G=4` | `Q=2`, `p=2`, `nw=2` | `-0.1029` (`0.902×`) | `-0.0289` (`0.972×`, `CG`) | `-0.6135` (`0.541×`) | `0.382/0.725/0.434` | `-0.5889` (`+0.00024`) | `6.02` |
| `minicpm5_2b_b` (`openbmb/MiniCPM5-2B-Base`) | `OpenBMB` / **`GQA`** | (16,2,128,42) `G=8` | `Q=2`, `p=4`, `nw=2` | `+0.1897` (`1.209×`) | `-0.0241` (`0.976×`, `CG`) | `-0.3622` (`0.696×`) | `0.231/0.333/0.234` | `-0.4044` (`+0.00052`) | `5.09` |
| `pleias_3b_prev` (`PleIAs/Pleias-3b-Preview`) | `PleIAs` / **`GQA`** | (32,8,96,22) `G=4` | `Q=2`, `p=2`, `nw=4` | `+0.4526` (`1.572×`) | `-0.3689` (`0.691×`, `CG`) | `-0.3000` (`0.741×`) | `0.385/0.517/0.244` | `-0.0757` (`+0.00001`) | `6.62` |
| `sarvam_1_2b` (`sarvamai/sarvam-1`) | `SarvamAI` / **`GQA`** | (16,8,128,28) `G=2` | `Q=2`, `p=1`, `nw=2` | `+0.0084` (`1.008×`) | `-0.0212` (`0.979×`, `CG`) | `-0.4292` (`0.651×`) | `0.259/0.399/0.258` | `-0.0263` (`-0.00001`) | `5.77` |
| `starcoder2_3b` (`bigcode/starcoder2-3b`) | `BigCode` / **`GQA`** | (24,2,128,30) `G=12` | `Q=2`, `p=6`, `nw=2` | `-0.1461` (`0.864×`) | `-0.0175` (`0.983×`, `CG`) | `-0.6386` (`0.528×`) | `0.288/0.545/0.332` | `-0.4000` (`+0.00094`) | `5.97` |
| `ds_coder_1p3b_it` (`deepseek-ai/deepseek-coder-1.3b-instruct`) | `DeepSeek` / **`MHA`** | (16,16,128,24) `G=1` | `Q=1`, `p=1`, `nw=2` | `-0.1810` (`0.834×`) | `-0.0363` (`0.964×`, `CG`) | `-0.4834` (`0.617×`) | `0.247/0.401/0.296` | `-0.2389` (`-0.00005`) | `4.22` |
| `llmjp3_3p7b_it` (`llm-jp/llm-jp-3-3.7b-instruct`) | `NII_LLMJP` / **`MHA`** | (24,24,128,28) `G=1` | `Q=1`, `p=1`, `nw=2` | `-0.4821` (`0.618×`) | `-0.0294` (`0.971×`, `CG`) | `-0.5133` (`0.599×`) | `0.252/0.422/0.408` | `-0.0236` (`-0.00002`) | `9.93` |
| `mellum_4b_py` (`JetBrains/Mellum-4b-sft-python`) | `JetBrains` / **`MHA`** | (24,24,128,30) `G=1` | `Q=1`, `p=1`, `nw=2` | `-0.2643` (`0.768×`) | `-0.0268` (`0.974×`, `CG`) | `-0.5080` (`0.602×`) | `0.328/0.558/0.421` | `-0.4816` (`+0.00002`) | `10.57` |
| `olmo2_1b_it` (`allenai/OLMo-2-0425-1B-Instruct`) | `AI2` / **`MHA`** | (16,16,128,16) `G=1` | `Q=1`, `p=1`, `nw=2` | `-0.2417` (`0.785×`) | `-0.0184` (`0.982×`, `CG`) | `-0.4778` (`0.620×`) | `0.223/0.355/0.293` | `-0.5153` (`+0.00029`) | `3.90` |
| `sailor_1p8b_c` (`sail/Sailor-1.8B-Chat`) | `Sail_SeaAI` / **`MHA`** | (16,16,128,24) `G=1` | `Q=1`, `p=1`, `nw=2` | `-0.1866` (`0.830×`) | `-0.0259` (`0.974×`, `CG`) | `-0.4712` (`0.624×`) | `0.249/0.401/0.299` | `-0.0882` (`+0.00004`) | `5.14` |
| `salamandra_2b_it` (`BSC-LT/salamandra-2b-instruct`) | `BSC` / **`MHA`** | (16,16,128,24) `G=1` | `Q=1`, `p=1`, `nw=2` | `-0.1813` (`0.834×`) | `-0.0253` (`0.975×`, `CG`) | `-0.4737` (`0.623×`) | `0.249/0.400/0.299` | `-0.0075` (`-0.00000`) | `5.93` |
| `smollm2_1p7b_it` (`HuggingFaceTB/SmolLM2-1.7B-Instruct`) | `HuggingFaceTB` / **`MHA`** | (32,32,64,24) `G=1` | `Q=1`, `p=1`, `nw=2` | `-0.2444` (`0.783×`) | `-0.0345` (`0.966×`, `CG`) | `-0.6302` (`0.532×`) | `0.231/0.433/0.295` | `-0.1106` (`-0.00012`) | `4.87` |
| `stablelm2_1p6b_c` (`stabilityai/stablelm-2-1_6b-chat`) | `StabilityAI` / **`MHA`** | (32,32,64,24) `G=1` | `Q=1`, `p=1`, `nw=2` | `-0.1699` (`0.844×`) | `-0.0319` (`0.969×`, `CG`) | `-0.6235` (`0.536×`) | `0.264/0.496/0.314` | `-0.2159` (`-0.00033`) | `4.75` |

*Table 1 Note:* `p = actual_kv_reuse_passes = ceil(G / Q_TILE)`. `CG` / `EA` in `H2` indicates full 16-step CUDA-Graph capture (`CG`) vs matched-eager fallback (`EA`; **`0` fallbacks occurred — all `24/24` captured `CG`**).

---

## 3. Primary Full-Rank-3 Confirmatory `Holm(3)` Verdicts

### Table 2. Locked `I_3` Matched CUDA-Graph `Holm(3)` (`all_OK`, `G = 24`, Exact `2^G` Two-Sided Sign-Flip)

| Endpoint (`C=I_3`, `α_FWER=0.05`, `S=32` fixed, matched CUDA Graph) | `G` | Mean log | Geomean | Med (`SD`, `dz`) | `n_pos/n_neg/n_tie` (sign `p`) | Exact `2^G` `p_2s` | **`p_Holm(3)`** / `p_Bonf` | `BCa 95% CI` | `LOLO` | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`H1`**: Iso `K=8192` `log(V11/FP16_SplitK)` | `24` | `-0.100193` | **`0.9047×`** | `-0.1580` (`0.2144`, `dz=-0.47`) | 7/17/0 (`0.063915`) | `0.032255` (`541152/16777216`, `exact_2pow24`) | **`0.032255`** / `0.096766` | `[-0.1762, -0.0057]` | `18/24` | **`REJECT_FASTER (marginal*)`** |
| **`H2`**: E2E-16 `K=2048` `log(V11/FP16_SplitK)` | `24` | `-0.046755` | **`0.9543×`** | `-0.0256` (`0.0809`, `dz=-0.58`) | 1/23/0 (`2.98e-06`) | `3.58e-07` (`6/16777216`, `exact_2pow24`) | **`1.07e-06`** / `1.07e-06` | `[-0.0995, -0.0250]` | `24/24` | **`REJECT_FASTER`** |
| **`H3`**: Iso `K=8192` `log(V11/V00 #33)` | `24` | `-0.490805` | **`0.6121×`** | `-0.4957` (`0.3143`, `dz=-1.56`) | 1/23/0 (`2.98e-06`) | `4.41e-06` (`74/16777216`, `exact_2pow24`) | **`8.82e-06`** / `1.32e-05` | `[-0.5733, -0.2870]` | `24/24` | **`REJECT_FASTER`** |

*Table 2 Robustness Note:* Sorted `Holm(3)` step-down multipliers: `H2` rank-1 (`3.58e-07 × 3 = 1.07e-06`), `H3` rank-2 (`4.41e-06 × 2 = 8.82e-06`), `H1` rank-3 (`0.032255 × 1 = 0.032255`). Exact paired Wilcoxon `p` / `drop2_each_tail` trimmed mean: `H1`: `p = 0.026928`, `trim = -0.1157`; `H2`: `p = 3.58e-07`, `trim = -0.0271`; `H3`: `p = 6.39e-05`, `trim = -0.5227`. Exact `2^G` sign-flip assumes model-level joint sign symmetry; the unweighted binomial sign test confirms direction *without* symmetry assumptions for **`H2` and `H3`** (`p = 2.98e-06`, `23/24`), whereas **`H1` is non-significant on the unweighted sign test** (`p = 0.063915`, `17/24`) and Bonferroni (`p = 0.096766`). `LOLO 18/24` on `H1` reflects that dropping any one of the `6` largest `H1` winners pushes `p_2s > 0.05`.

---

## 4. Exploratory `2×2×2` Design (Selected Graph/Eager Contrasts) & `K`-Scaling

### Table 3. Isolated Single-Layer Cross-Model Median Latencies (`24` interleaved reps, `S=32`, `ms`)

| `K` | `V00` (g) | `V10` (g) | `V01` (g) | **`V11` (g)** | `Q10` (g) | `FP16_SK` (g) | `V11/FP16` (g, `mean_log` gm, wins) | `V11/V00` (g, `mean_log` gm) | `V11/FP16` (eager, `mean_log` gm, `ms`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`2048`** | `0.1486` | `0.1083` | `0.0861` | **`0.0889`** | `0.1125` | `0.1017` | **`0.9505×`** (`17/24`) | `0.6660×` | `1.1168×` (`0.1583/0.1455`) |
| **`4096`** | `0.2633` | `0.1818` | `0.1459` | **`0.1464`** | `0.1946` | `0.1718` | **`0.9133×`** (`18/24`) | `0.6358×` | `1.0461×` (`0.2376/0.2189`) |
| **`8192`** | `0.4580` | `0.3303` | `0.2594` | **`0.2573`** | `0.3529` | `0.3044` | **`0.9047×`** (`17/24`) | `0.6121×` | `0.9779×` (`0.3515/0.3523`) |

### Table 4. Exploratory Factorial Implementation Contrasts at `K = 8192` (Outside Confirmatory `I_3`)

| Factorial Contrast (`K = 8192`, `G = 24`) | Mean log | Geomean | Med log | `+/−/0` | Exact `2^G` `p_2s` | `BCa 95% CI` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `V01 / V00` (bundled coalesced K + factorized QK + single-pass V, `Q_TILE=1`, coh.) | `-0.46349` | **`0.6291×`** | `-0.5130` | 1/23/0 | `2.67e-05` | `[-0.5526, -0.2065]` |
| `V10 / V00` (non-coalesced grouped-kernel impl. contrast, `Q_TILE<=2`*, coh.) | `-0.33381` | **`0.7162×`** | `-0.2970` | 1/23/0 | `1.19e-06` | `[-0.4033, -0.2497]` |
| `V11 / V01` (marginal GQA-grouping given coalesced, coh.*) | `-0.02930` | **`0.9711×`** | `-0.0089` | 7/17/0 | `0.114552` | `[-0.0692, -0.0005]` |
| `V11 / V10` (marginal coalesced given GQA-grouping, coh.) | `-0.15897` | **`0.8530×`** | `-0.1579` | 1/23/0 | `2.85e-04` | `[-0.2047, -0.0407]` |
| `2×2` interaction `log((V11/V10)/(V01/V00))` (coh.) | `+0.30451` | **`1.3560×`** | `+0.3424` | 23/1/0 | `9.06e-06` | `[+0.1847, +0.3711]` |
| `V11 / V00` (coherent `log(med_V11/med_V00)` total) | `-0.49279` | **`0.6109×`** | `-0.4995` | 1/23/0 | `4.41e-06` | `[-0.5762, -0.2875]` |
| `V11 / V00` (**locked `H3` estimator**: `mean_rep(log(V11/V00))`) | `-0.49080` | **`0.6121×`** | `-0.4957` | 1/23/0 | `4.41e-06` | `[-0.5733, -0.2870]` |
| `V11 / Q10` (`KIVI_Q00` coalesced vs `Q10` per-token, `mean_rep`) | `-0.24913` | **`0.7795×`** | `-0.1968` | 1/23/0 | `5.96e-07` | `[-0.3093, -0.1910]` |
| `V11 / FP16_SplitK` (matched CUDA-Graph, **locked `H1`**) | `-0.10019` | **`0.9047×`** | `-0.1580` | 7/17/0 | `0.032255` | `[-0.1762, -0.0057]` |
| `V11 / FP16_SplitK` (matched eager, `mean_rep`) | `-0.02231` | **`0.9779×`** | `-0.0703` | 7/17/0 | `0.538938` | `[-0.0820, +0.0563]` |
| `V11` wall `graph / eager` (dispatch savings, `mean_rep`) | `-0.22720` | **`0.7968×`** | `-0.2368` | 0/24/0 | `1.19e-07` | `[-0.2503, -0.2046]` |

*Table 4 Note (Estimator Coherence & Identical-Kernel Control):* All `coh.` rows compute `log(median_event_ms_graph[A]) − log(median_event_ms_graph[B])` per model, so both marginal paths agree **within floating-point precision** (`max |residual| across K = 1.11e-16 < 10^-12`; note that exact algebraic closure is a property of the `log(median)` difference estimator itself, not independent empirical validation). The locked `H3` row uses per-rep `mean_rep(log(V11/V00)) = -0.49080` (`Δ = +0.00198` from `log(med)` vs `mean(log)`). `*` `V10/V00` cannot be attributed purely to GQA head reuse because compiled register counts differ even at `G=1` (e.g., `255` vs `238` at `hd=128`, Table 6). Pooled `V11/V01` (`p_2s = 0.114552` NS, though BCa `[-0.0692, -0.0005]` barely excludes `0` due to skewness/asymmetry) mixes `16` `GQA` models (`-0.04112`, `0.9597×`, `10/16` faster, `p_2s = 0.143188`) with `8` `MHA` identical-`Q_TILE=1`-config models (`-0.00565`, `7/8` neg, `p_2s = 0.039062`, `BCa = [-0.0114, -0.0020]`). For `Table 3`, note `median_of_paired_ratios` at `K=8192` is `0.8544×` vs `mean_log` geomean `0.9047×`, and the `K=8192` harness interaction (`graph − eager` on `V11/FP16`) is **`-0.07788`** (`0.9251×`, `22/24`, `p_2s = 1.83e-04`). Eager-mode `V11/FP16` shifts across `K`: `K=2048` **`1.1168×`** (`23/24` slower, `p_2s=3.58e-07`), `K=4096` `1.0461×` (`13/24` faster, `p_2s=0.117590` NS), `K=8192` `0.9779×` (`17/24` faster, `p_2s=0.538938` NS).

- **Separate-Pass `torch.profiler` (`K=8192` graph, profiling disabled during timed runs):** mean / median device kernel `μs/rep` — `V00`: **`369.33` / `355.31` μs**, `V11`: **`225.63` / `207.65` μs**, `Q10`: `279.82` / `267.12` μs, `FP16_SplitK`: **`259.74` / `253.75` μs**. *(The `~49.7 μs` gap vs. Table 3's CUDA-Event replay median `257.33 μs` for `V11` may reflect event-bracketed graph-replay overhead and/or separate profiling-pass effects — not isolated here; device-kernel ordering agrees.)*
- **Descriptive Context vs `#33` (non-confirmatory, different harness & `FP16` `num_warps`):** `#33` isolated `K=8192` cross-model medians (`best_S`, eager): `KIVI=0.4197` / `Q10=0.3523` / `FP16_SK=0.3183` ms vs `#34` eager (`S=32`, `nw=4/8`): `V11=0.35152` / `V00=0.53298` / `FP16_SK=0.35232` ms vs `#34` graph: `V11=0.25733` / `FP16_SK=0.30438` ms.

---

## 5. `GQA` vs `MHA` Strata, Non-Inferiority & `sm_75` Register/Spill Audit

- **`GQA` (`n = 16`):** `H1 (V11/FP16)` mean `-0.02833` (**`0.9721×`**, `9/16` faster); `H2 (E2E-16)` mean `-0.05585` (**`0.9457×`**); `H3 (V11/V00)` mean `-0.47489` (**`0.6220×`**).
- **`MHA` (`n = 8`, pre-registered non-inferiority margin `log(1.03) = +0.029559`):** `H1 (V11/FP16)` mean `-0.24391` (**`0.7836×`**, `8/8` faster); `H3 (V11/V00)` mean `-0.52263` (**`0.5930×`**), BCa 95% upper bound **`-0.488620` < `+0.029559` → Non-Inferiority `PASS = True`**.
- **Exploratory Spearman Correlations (unadjusted):** `ρ(H1, H_kv × D) = -0.5958` (`p_perm=0.00270`, 95% CI `[-0.8106, -0.2884]`); pooled `ρ(H1, G) = +0.6291` (`p_perm=0.00165` — confounded by the `MHA [G=1]` vs `GQA` dichotomy); **`GQA`-only `ρ(H1, G) = +0.1930` (`p_perm=0.46873`, 95% CI `[-0.4297, 0.6551]`)**; `ρ(log(V11/V01), G) = -0.2264` (`p_perm=0.28424`).

### Table 5. `GQA` Breakdown by Group Size `G` (Unadjusted Descriptive)

| `G` | `n` | `ceil(G/Q_TILE)` | `H1` `V11/FP16` | `H3` `V11/V00` | `V11/V01` (marginal GQA) | Models |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `G=2` | `4` | `[1]` | `-0.1773` (**`0.8375×`**) | `-0.6738` (`0.5098×`) | `-0.0220` (`0.9782×`) | `eurollm_1p7b_it`, `falcon3_1b_it`, `gemma2_2b_elm`, `sarvam_1_2b` |
| `G=3` | `1` | `[2]` | `+0.0864` (**`1.0902×`**) | `-0.4064` (`0.6660×`) | `+0.1280` (`1.1365×`) | `hermes3_l32_3b` |
| `G=4` | `9` | `[2]` | `+0.0140` (**`1.0141×`**) | `-0.3884` (`0.6781×`) | `-0.0804` (`0.9227×`) | `apertus11_1p5b_it`, `danube3_4b_b`, `exaone4_1p2b`, `fox1_1p6b_it`, `glm_edge_4b_c`, `hymt2_1p8b`, `kanana2_3b_it`, `midm2_mini_it`, `pleias_3b_prev` |
| `G=8` | `1` | `[4]` | `+0.1897` (**`1.2089×`**) | `-0.3622` (`0.6961×`) | `+0.0880` (`1.0920×`) | `minicpm5_2b_b` |
| `G=12` | `1` | `[6]` | `-0.1461` (**`0.8641×`**) | `-0.6386` (`0.5280×`) | `-0.0623` (`0.9396×`) | `starcoder2_3b` |

### Table 6. Compiled `sm_75` Stage-1 Register Counts (`max_spills = 0`)

| `head_dim` | `num_warps` | `V00` `(regs, spills)` | `V10` `(regs, spills)` | `V01` `(regs, spills)` | `V11` `(regs, spills)` |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `64` | `2` | `[(128, 0)]` | `[(96, 0), (125, 0)]` | `[(96, 0)]` | `[(96, 0), (128, 0)]` |
| `96` | `4` | `[(245, 0)]` | `[(233, 0)]` | `[(216, 0)]` | `[(248, 0)]` |
| `120` | `8` | `[(214, 0)]` | `[(235, 0)]` | `[(242, 0)]` | `[(241, 0)]` |
| `128` | `2` | `[(238, 0)]` | `[(255, 0)]` | `[(167, 0)]` | `[(167, 0), (242, 0)]` |
| `256` | `4` | `[(204, 0)]` | `[(255, 0)]` | `[(125, 0)]` | `[(167, 0)]` |

---

## 6. Full-Model E2E-16 `K=2048` Decode & Equal-Byte Fidelity Gate

- **E2E-16 `K=2048` Matched Harness:** All **`24/24`** checkpoints captured full 16-step unrolled CUDA Graphs (`0` fallbacks).
  - Cross-model medians (graph): `V11=372.56` / `V00=384.01` / `Q10=379.43` / `FP16_SK=377.19` ms.
  - Cross-model medians (eager): `V11=740.86` / `V00=740.42` / `Q10=736.88` / `FP16_SK=721.94` ms.
  - `matched V11/V00`: mean `-0.03571` (**`0.9649×`**); `eager V11/FP16`: mean `+0.02183` (`1.0221×`, **`20/24` slower**, sign `p=0.001544`, Wilcoxon `p=0.003901`, **exact sign-flip `p_2s=0.642786` NS**, `BCa [-0.0929, +0.0624]`); `V11 graph/eager` (dispatch elimination): mean `-0.72614` (**`0.4838×`**).
  - Mean KV backing footprint ratio `FP16 / V11`: **`2.97×`** (`V11 == V00` bytes exact on all `24/24` models: `True`; lower than Table 3's isolated `4.22–4.47×` packed ratio because E2E `K=2048` caches include `slack_per_head=18` and the FP16 residual ring buffer).
- **Equal-Byte `K=2048` `KL_full` Fidelity Gate (`FP64`, zero-eps, `24` prompts/model):**
  - Mean `KL_full`: `V11 = 0.112046`, `V00 = 0.111900`, `FP16_bm = 0.435583` nats.
  - `V11 − FP16_bm`: mean **`-0.323537` nats** (median `-0.114313`, leave-`hymt2`-out `-0.242500`, `0/24/0`, `p_2s=1.19e-07`).
  - Comparison to `#33` published `H3` (`-0.323610` nats): difference **`+0.000073` nats** (max per-model `|diff| = 0.001115`; descriptive consistency check).
  - Storage-invariance vs. small numerical output drift (`V11 − V00`): backing bytes `V11 == V00` **`24/24`** (`tol=0`) and `K`-transpose invertibility **`0` fails**, while output `ΔKL(V11−V00)` shows small drift consistent with FP reassociation (not isolated separately from kernel order): mean **`+0.000147` nats** (`15/9/0`, `BCa = [+0.000030, +0.000385]` — do not interpret as rejecting the null given NS exact `2^24` `p_2s = 0.087868` and NS sign `p = 0.307456`; skewed BCa at `G=24` can be anti-conservative), max `|ΔKL| = 0.001630`). Conservative `FP16_bm >= V11`: **`24/24`** (`+204,800..+2,713,600 B`, `K_bm = 674..699`).

---

## 7. Limitations, Disclosures & 1-Click Reproducibility

1. **`H1` Sensitivity & Regime Scope:** `H1` survives the pre-registered magnitude-weighted exact `2^24` sign-flip + `Holm(3)` (`p_Holm = 0.032255`), and exact Wilcoxon (`p = 0.026928`) concurs, with `BCa 95% CI = [-0.1762, -0.0057]` and `LOLO = 18/24`, while unweighted sign test (`p = 0.063915`) and `Bonferroni(3)` (`p = 0.096766`) are **NS**. The pooled win is driven primarily by **`MHA` (`8/8` faster, `0.7836×`)**, while `GQA` alone is `9/16` faster (`0.9721×`, `p_2s = 0.615265` NS); pooled `ρ(H1, G) = +0.6291` (`p=0.00165`) is confounded by `MHA [G=1]`, whereas `GQA`-only `ρ(H1, G) = +0.1930` (`p=0.46873`). Register counts are **not** uniquely explanatory: `V11` uses `96–242` regs on pow2 `hd` (incl. **`242` regs at `hd=128, G≥2`**), comparable to `241` (`hd=120, nw=8`, `danube3_4b_b`: `H1=+0.3151, H3=+0.8073`) and `248` (`hd=96, nw=4`, `pleias_3b_prev`: `H1=+0.4526` yet `H2=-0.3689`, driver unisolated here).
2. **`MHA` `V11/V01` Control & `GQA` Marginal Estimate:** When `G=1`, `Q_TILE=1` selects the same launch rule for `V11` and `V01`; empirically `7/8` `MHA` checkpoints measured slightly negative (`mean = -0.00565`, `p_2s = 0.039062`, `BCa = [-0.0114, -0.0020]`), which may reflect arm-ordering/thermal drift rather than zero-mean noise and should be kept in mind when interpreting `GQA` marginal `V11/V01 = -0.04112` (`0.9597×`, `10/16` faster). Note also that `MHA` non-inferiority (`upper = -0.48862 < log(1.03)`) was pre-registered against frozen `V00`, not `FP16_SplitK`.
3. **`H2` Outlier Transparency:** `pleias_3b_prev` (`H2=-0.3689`, `0.691×`) shifts the `H2` mean (`-0.046755`), whereas the median (`-0.0256` = `0.9747×`), drop-2 trimmed mean (`-0.0271`), and leave-`pleias_3b_prev`-out mean (`-0.03275` = `0.9678×`, **`22/23` faster**) remain solidly negative with `LOLO = 24/24`.
4. **Single-GPU `Tesla T4 (sm_75)` & Batch-1 Scope:** No Hopper/Blackwell (`sm_90`/`sm_100`) or multi-sequence paged batching results are claimed; `0` `L4`/`A100` runtimes were eligible during the pool probe.
5. **Baseline `num_warps` Sensitivity:** `FP16_SplitK` uses `nw=4/8` (pre-registered in `omri_paper34_t4_kernel_diag.json`), which differs from `#25/#33`'s `nw=2/4`; future work should sweep `FP16_SplitK` warp counts symmetrically on `sm_75`/`sm_90`.
6. **Forced-Token Continuation in Block C:** To eliminate argmax trajectory divergence across arms and enable exact CUDA-Graph replay, Block C feeds an identical 16-token forced continuation across `V11`, `V00`, `Q10`, and `FP16_SplitK` (strictly measuring systems decode latency, zero quality scoring).
7. **Pure-NumPy 1-Click Verifier:** `verify_paper34_numbers.py` (`0` GPU, `0` internet) independently recomputes exact `2^24` sign-flip `p`-values, `Holm(3)`, `tol=0` byte checks, `0` spills, `k_transpose_bitexact`, and pre-registration timestamp ordering.
8. **Self-Deposited Preprint Notice:** This CERN Zenodo preprint has **not** been peer-reviewed. Software (`Apache-2.0`), empirical datasets, pre-registration receipts, and consilium reviews (`CC-BY-4.0`) are openly archived.

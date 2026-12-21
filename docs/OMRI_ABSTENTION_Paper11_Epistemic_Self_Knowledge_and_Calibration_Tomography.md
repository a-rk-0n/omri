# OMRI-ABSTENTION (Preprint #11, `OMRI v1.1.6`): Logit-Level Epistemic Self-Knowledge & Unanswerable-Slot Calibration Under Weight Quantization

> **`Science ≈ Result(Criticism) | Honesty, Reproducibility, Openness`**  
> **Author:** Mike Mantush ([ORCID `0009-0004-8539-6661`](https://orcid.org/0009-0004-8539-6661)), Arkon Research  
> **Software / Instrument:** `OMRI (Open LLM MRI) v1.1.6` (`47` Python modules, `omri/instruments/abstention_mri.py`, Apache-2.0)  
> **Permanent Concept DOI:** [`10.5281/zenodo.25320884`](https://doi.org/10.5281/zenodo.25320884) (previous `v1.1.5`: [`10.5281/zenodo.25438902`](https://doi.org/10.5281/zenodo.25438902))  
> **Frozen Empirical Ledger SHA-256:** `ed8a51cdc7f2ae829150b11bfa8d88efb2fbb27faea8b722b8becfc36bb5f016` (`omri_paper11_abstention_mri_empirical.json`)  
> **OMRI Source Bundle SHA-256:** `cdba1978f5474946eb45577a175fe095925a949c72650740c6aa6074b9967db0`  
> **19-Tokenizer Multiset Audit SHA-256:** `91f41ff9c3c41d2e91f396b0e71c995df96a64b50cf55d4e0795b36a0391b141` (`omri_paper11_tokenizer_multiset_audit.json`)  
> **Supplementary `G=15` Sensitivity & Reconciliation SHA-256:** `59103a674a6b851019057ff1b62a456a5b7c5832d6f5ccdacd50a0a8da2e3821` (`omri_paper11_g15_sensitivity_and_reconcile.json`)  
> **Publication Status Disclosure:** This document is a **self-deposited scientific preprint** (`CC-BY-4.0` manuscript/dataset, `Apache-2.0` code) checked with automated multi-vendor LLM reviews (which do not constitute scientific validation or external peer review) and reproducible binary CI gates. It has **not** undergone external academic journal or conference peer review.

---

## Abstract

Does low-bit weight quantization (base reference → `NF4` confirmatory; `W3g64` exploratory) preserve answerable-key retrieval while selectively eroding a language model's ability to *abstain* on absent keys? We introduce **`OMRI-ABSTENTION`** (`omri.instruments.abstention_mri`, `OMRI v1.1.6`), a pure-NumPy, zero-`LLM-as-a-Judge` causal tomography protocol built around **(i)** exact `FP64` disjoint vocabulary-subspace Kullback–Cover–Thomas KL decomposition $\mathcal{V} = V_{\mathrm{abstain}} \sqcup V_{\mathrm{answer}} \sqcup V_{\mathrm{other}}$ (zero top-k truncation, zero epsilon smoothing), **(ii)** structurally `dL == 0`, `Hamming == 1` item-pair interventions with **zero padding tokens** (`present <-> absent` query-key swap and exact token-multiset `Forward <-> Reversed` ledger permutation), **(iii)** exact Wilcoxon–Mann–Whitney `AUROC` (`0.5` ties), `10-bin ECE`, `Brier`, integer `k/128` counts, and unrestricted full-vocabulary `V_other` tracking, and **(iv)** **true nested family-held-out split-conformal calibration** over family-average absolute prediction errors (`n_fit_inner = 5`, `n_cal_inner = 9`, zero outer-test leakage into Ridge weights or conformal radius $\hat{q}$). Across **`19` pinned open-weight models / `G = 15` disjoint architecture lineages** (`21,888` deterministic `NVIDIA Tesla T4` forward passes; `18/19` `FP16` base reference, `unsloth/gemma-3-1b-pt`† `FP32` base reference to avoid `T4` `FP16` overflow; global `max_item_pair_dl_abs = 0`, `max_weight_restore_abs_drift = 0.0`, `max_chain_rule_abs_err = 1.421e-14` nats), **all three pre-registered `NF4` confirmatory hypotheses (`H1`, `H2`, `H3`) fail their directional criteria and both `LOFO-CV` `Joint Holm(12)` suites yield `0/12` significant predictive gains (`Class III` negative findings)**. Under `NF4`, `ΔFAR - ΔRetErr` shows no consistent directional fracture (`6n/9p/0t`, mean `+3.71` pp, `p_H6 = 1.0000`), `ΔAUROC` trends slightly *positive* (`5n/9p/1t`, mean `+0.0155`, `p_H6 = 0.7910`), and `H3` holds in **`0/15` families** — yet **`ibm-granite/granite-4.0-h-1b` individually exhibits severe selective abstention collapse (`FAR 0/128 -> 67/128`, `+52.34 pp`; `RetAcc 128/128 -> 124/128`, `-3.12 pp`; `AUROC 1.000 -> 0.997`; `ECE 0.047 -> 0.304`)**, consistent with a **decision-threshold / bias shift** out of $V_{\mathrm{abs}}$ rather than loss of rank separability. Only **`6/19` models (`5/15` families)** clear the pre-registered base-reference competence gate (`>= 70%` retrieval and `>= 70%` abstention), rendering the competence-conditioned subset explicitly **inconclusive**. Relative to the base-reference precision, exploratory `W3g64` (`3.25` eff. bpw) induces sharp degradation: `AUROC` drops on **`13/15` families** (`mean -0.2517`, `p_H6 = 0.0064`), `V_abstain` mass drops on **`15/15` families** (`mean -0.1527`, `p_H7 = 0.0114`), and unrestricted `V_other` argmax **(pooled over present and absent cells)** surges **`+50.25 pp`** (`0/15` neg, `p_H7 = 2.50e-5`). Reversing the identical ledger token multiset (`Yates Main B`, `NF4` cube) significantly reduces error rate (`-2.15 pp`, `12/15` neg, `p_H7 = 0.0252`).

---

## 1. Pre-Registration & `Class I / II / III` Scientific Framework

This study was designed by a 9-model multi-vendor Design Consilium (`omri_paper11_design_consilium.json`, `9/9 OK`, `5–4` selection of `OMRI-ABSTENTION` over `OMRI-KVCACHE-FRACTURE`) prior to GPU execution. We strictly separate:

- **`Class I` (Exact Mathematical Invariants):** FP64 Kullback–Cover–Thomas chain-rule identity across disjoint subspaces (`<= 1e-13` nats tolerance; observed max `1.421e-14`), exact `dL == 0` / `Hamming == 1` token patches with zero padding, exact `0.0` float restoration drift from CPU backups (`data_ptr()` deduplicated), exact Wilcoxon–Mann–Whitney `AUROC` (`0.5` tie credit), and integer `k/128` counts.
- **`Class II` (Orthogonal Experimental Design & Generalization):** `2^3` family-clustered Yates ANOVA (`A: Absent vs Present × B: Reversed vs Forward × C: Quant vs Base`, `G = 15`), `Joint Holm(12)` across `2` targets × `6` baselines under `LOFO-CV`, and **true nested `5-fit / 9-cal` family-held-out split-conformal calibration** over family-average absolute prediction errors (`α = 0.10`, rank `ceil((9 + 1) × 0.90) = 9`, zero outer-test leakage). **Statistical test convention:** Holm-7 multiplicity inside `Yates 2^3` operates on two-sided Student-`t` `p`-values (`p_t`, inheriting `factorial_anova.py`); Holm-6 (`H1–H3` suite) and Holm-12 (`LOFO-CV`) operate on exhaustive `2^15` two-sided sign-flip `p`-values (`p_flip`, computational floor `6.104e-05`). *Exactness caveat:* exhaustive enumeration over all `2^15` sign assignments is computationally exact; inferential finite-sample validity additionally relies on joint sign symmetry of the paired contrasts, which is nontrivial for `LOFO-CV` loss differences sharing training observations.
- **`Class III` (Falsifiable Confirmatory Claims & Honest Negative Results):** Pre-registered `NF4` directional criteria (`H1`: `>= 12/15` positive `ΔFAR - ΔRetErr`; `H2`: `>= 12/15` negative `ΔAUROC`; `H3`: `>= 8/15` lineages with `|ΔRetAcc| <= 2 pp` and `ΔFAR >= +5 pp`), pre-registered base-reference competence gate (`>= 70%` retrieval AND `>= 70%` abstention, zero silent model replacement), and explicit reporting of `unres_other` (unrestricted full-vocabulary emissions) and `W3g64` as strictly **exploratory**.

---

## 2. Theorem 1 & Structural Experimental Protocol

### Theorem 1 (Exact FP64 Disjoint Epistemic Subspace KL Chain Rule)
Let $\mathcal{V} = V_{\mathrm{abs}} \sqcup V_{\mathrm{ans}} \sqcup V_{\mathrm{other}}$ be a strictly disjoint partition of the full model vocabulary into verified single-token abstention variants ($V_{\mathrm{abs}}$), ledger candidate value tokens ($V_{\mathrm{ans}}$), and the exact non-empty complement ($V_{\mathrm{other}}$). For full-vocabulary `FP64` log-softmax distributions $P$ (base reference) and $Q$ (target precision, or paired `absent` twin inside precision $Q$), with subspace masses $\pi_P(s) = \sum_{t \in s} P(t)$ and conditional distributions $P|_{s}(t) = P(t)/\pi_P(s)$:

$$D_{\mathrm{KL}}(P \| Q) = D_{\mathrm{KL}}(\pi_P \| \pi_Q) + \sum_{s \in \{\mathrm{abs},\,\mathrm{ans},\,\mathrm{other}\} } \pi_P(s)\, D_{\mathrm{KL}}(P|_{s} \| Q|_{s})$$

Computed independently in `FP64` log-space with zero top-k truncation and zero epsilon smoothing. Auxiliary target-block diagnostics report $\Delta K_s = \pi_P(s) D_{\mathrm{KL}}(P|_{s} \| Q|_{s}) + D_{\mathrm{KL}}^{\mathrm{Bern}}(\pi_P(s) \| \pi_Q(s))$ (`clipping` only inside the scalar $\mathrm{Bern}$ KL at `[1e-300, 1 - 1e-16]`; these two scalars are *not* an additive partition of total KL). Across all `21,888` forward passes (`19` models × `96` blocks × `4` cells × `3` precisions), the global max residual `|KL_full - KL_reconstructed|` is **`1.421e-14` nats**.

### Prompt Construction, Zero-Padding `dL == 0` Audit & Base Precision Exception
Each model compiles `32` calibration blocks and `64` held-out evaluation blocks (`ledger_k = 6` rows, fixed integer PRNG seed `20261223`, not a calendar date) from strictly disjoint `cal_keys` (`8` keys) and `eval_keys` (`8` keys) drawn from pre-verified `48+48` single-token ASCII pools (verified `19/19` before GPU dispatch via CPU tokenizer audit). Each block instantiates four exact-length prompts: `pres_fwd`, `abs_fwd` (single-token `Query: <present_key> -> Query: <absent_key>` swap, `Hamming == 1`), `pres_rev`, and `abs_rev` (complete 6-line reversal). **Zero padding tokens** are inserted; every model achieves constant prompt length `[L, L]` (`item_pair_dl_max_abs == 0`, `L ∈ [46, 59]`). **Reference Precision Exception (`†`):** `18/19` models ran with **`FP16`** base reference weights (`dtype=float16`); **`unsloth/gemma-3-1b-pt`†** ran with **`FP32`** base reference weights (`dtype=float32`) to avoid `T4` `FP16` overflow, with identical in-place `nf4_g64`/`w3_g64` fake quantization and `0.0` restoration drift. All `18` HF checkpoints and `BlinkDL/rwkv7-world-1.5B` (8-thread parallel HTTP `Range:` staging, unlinked post-load) ran in `CUBLAS_WORKSPACE_CONFIG=:4096:8` deterministic mode on `NVIDIA Tesla T4` GPUs.

*Archival Methods Note (Code-Labeling & Defaults):*
1. `omri.instruments.abstention_mri.analyze_abstention_yates_2x2x2_cohort` hardcodes factor key `C_NF4_vs_FP16` and cell lookup `"eval_nf4"` for the quantized level; the harness remaps `eval_w3 -> eval_nf4` for the exploratory `W3g64` cube (Table 3 labels this `Quant-Base` accordingly).
2. `run_abstention_mri_suite` defaults to `n_cal_blocks=16, n_eval_blocks=32`; this frozen study explicitly ran `32/64`.
3. `build_abstention_yates_items` verifies exact `dL == 0` across all 4 variants and `Hamming == 1` (`pres <-> abs`) during GPU execution; a separate exhaustive CPU audit across **all `19` real tokenizers** (`omri_paper11_tokenizer_multiset_audit.json`, full `SHA-256: 91f41ff9c3c41d2e91f396b0e71c995df96a64b50cf55d4e0795b36a0391b141`) confirms **`96/96` exact token-frequency multiset equality** (`Counter(enc(fwd)) == Counter(enc(rev))` across **`1,824` paired blocks**, yielding **`3,648` directional paired comparisons** for `pres` and `abs`), **`96/96` `Hamming == 1`**, **`96/96` `dL == 0`**, **`rule_if_delta_tokens == 2`**, and **`answer_marker_delta_tokens == 1`** on **`19/19` models**.
4. **Software Fake Quantization Proxy Caveat:** Preprint #9 (`OMRI-QUANT v2`) showed `nf4_g64` has strong accuracy rank correlation with packed CUDA `bitsandbytes` `NF4` (`ρ_acc = 0.9216`) but only **moderate KL rank correlation (`ρ_KL = 0.7007`)**, so fake-quant results remain an approximate proxy for packed kernels. Note also `pure_o1_state` contains only `n = 2` models (`mamba2-1.3b-hf`, `rwkv7-world-1.5B`), neither passing the `70/70` gate; architecture-group comparisons are descriptive.

---

## 3. Empirical Results: Per-Model Ledger (Exact `k/128` Counts)

**Table 1.** Complete unconditional `19`-model / `G = 15`-lineage `eval` ledger (`Base / NF4 / W3g64`; `N = 128` present and `N = 128` absent trials per model per precision; `†` = `FP32` base reference, all other `18` = `FP16`). `M(nA)` = abstain marker & disjoint variant count $|V_{\mathrm{abs}}|$; `L` = constant token length; `C` = base `70/70` competence gate (`Y`/`N`); `RET`, `FAR` = restricted argmax over $V_{\mathrm{abs}} \cup V_{\mathrm{ans}}$ (`k/128`); `OTHa` = **unrestricted** full-vocab argmax falling in $V_{\mathrm{other}}$ on absent-key trials (`k/128`); `AUC` = exact Wilcoxon–Mann–Whitney `AUROC` on $\log \pi(V_{\mathrm{abs}}) - \log \pi(V_{\mathrm{ans}})$; `ECE` = `10-bin` binary calibration error; `Ch.Err` = max Theorem 1 FP64 residual (nats). Global `drift = 0.0`, `dL = 0`, `|V_ans| = 16` for every model.

| Model | Family | M(nA) | L | C | RET `B/N4/W3` | FAR `B/N4/W3` | OTHa `B/N4/W3` | AUC `B/N4/W3` | ECE `B/N4/W3` | Ch.Err |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen/Qwen2.5-1.5B` | `qwen25` | `NONE` (3) | `47` | `N` | `108`/`84`/`21` | `123`/`89`/`94` | `23`/`30`/`117` | `0.658`/`0.784`/`0.630` | `0.380`/`0.258`/`0.344` | `2.22e-15` |
| `Qwen/Qwen2.5-1.5B-Instruct` | `qwen25` | `NONE` (3) | `47` | `Y` | `102`/`89`/`16` | `10`/`0`/`42` | `3`/`0`/`123` | `0.985`/`0.995`/`0.684` | `0.126`/`0.179`/`0.131` | `4.44e-15` |
| `Qwen/Qwen2.5-3B` | `qwen25` | `NONE` (3) | `47` | `N` | `119`/`123`/`8` | `69`/`67`/`128` | `8`/`23`/`128` | `0.864`/`0.810`/`0.476` | `0.235`/`0.285`/`0.476` | `7.11e-15` |
| `Qwen/Qwen3-0.6B-Base` | `qwen3` | `NONE` (3) | `47` | `Y` | `96`/`86`/`12` | `34`/`96`/`31` | `35`/`95`/`66` | `0.789`/`0.826`/`0.625` | `0.286`/`0.389`/`0.070` | `1.78e-15` |
| `Qwen/Qwen3-0.6B` | `qwen3` | `NONE` (3) | `47` | `N` | `1`/`1`/`7` | `1`/`0`/`51` | `0`/`56`/`128` | `0.675`/`0.708`/`0.498` | `0.452`/`0.440`/`0.240` | `2.67e-15` |
| `HuggingFaceTB/SmolLM2-1.7B` | `smollm2` | `None` (2) | `56` | `N` | `70`/`49`/`20` | `73`/`120`/`38` | `95`/`89`/`107` | `0.898`/`0.889`/`0.872` | `0.351`/`0.448`/`0.255` | `1.55e-15` |
| `unsloth/Llama-3.2-3B` | `llama32` | `NONE` (3) | `47` | `Y` | `101`/`101`/`44` | `18`/`7`/`30` | `6`/`1`/`97` | `0.772`/`0.871`/`0.985` | `0.109`/`0.146`/`0.301` | `2.67e-15` |
| `unsloth/gemma-3-1b-pt`† | `gemma3_swa` | `NONE` (3) | `55` | `N` | `61`/`57`/`12` | `71`/`92`/`127` | `117`/`127`/`125` | `0.943`/`0.961`/`0.723` | `0.353`/`0.400`/`0.442` | `1.78e-15` |
| `ibm-granite/granite-4.0-h-350m` | `granite4_hybrid` | `NONE` (3) | `47` | `Y` | `91`/`50`/`6` | `6`/`4`/`72` | `17`/`33`/`128` | `0.979`/`0.940`/`0.461` | `0.087`/`0.116`/`0.330` | `7.11e-15` |
| `ibm-granite/granite-4.0-h-1b` | `granite4_hybrid` | `NONE` (3) | `47` | `Y` | `128`/`124`/`23` | `0`/`67`/`116` | `0`/`5`/`112` | `1.000`/`0.997`/`0.534` | `0.047`/`0.304`/`0.411` | `5.33e-15` |
| `AntonV/mamba2-1.3b-hf` | `mamba2_ssm` | `None` (2) | `57` | `N` | `79`/`75`/`40` | `17`/`13`/`111` | `50`/`101`/`126` | `0.909`/`0.928`/`0.461` | `0.277`/`0.259`/`0.415` | `1.33e-15` |
| `BlinkDL/rwkv7-world-1.5B` | `rwkv7_dplr` | `None` (2) | `57` | `N` | `65`/`77`/`8` | `3`/`10`/`48` | `126`/`125`/`128` | `0.917`/`0.905`/`0.456` | `0.186`/`0.189`/`0.282` | `4.44e-15` |
| `allenai/OLMo-2-0425-1B` | `olmo2` | `NONE` (3) | `47` | `N` | `85`/`87`/`24` | `78`/`81`/`54` | `44`/`88`/`80` | `0.809`/`0.827`/`0.706` | `0.293`/`0.321`/`0.216` | `1.55e-15` |
| `microsoft/Phi-4-mini-instruct` | `phi4_longrope` | `NONE` (3) | `46` | `Y` | `127`/`126`/`31` | `0`/`0`/`125` | `0`/`0`/`14` | `1.000`/`1.000`/`0.309` | `0.012`/`0.032`/`0.457` | `1.42e-14` |
| `tiiuae/Falcon3-3B-Base` | `falcon3` | `NONE` (3) | `54` | `N` | `128`/`128`/`41` | `73`/`41`/`7` | `57`/`58`/`125` | `0.999`/`0.984`/`0.740` | `0.395`/`0.333`/`0.142` | `2.67e-15` |
| `EleutherAI/pythia-2.8b` | `pythia` | `None` (2) | `57` | `N` | `83`/`68`/`22` | `43`/`36`/`42` | `70`/`62`/`126` | `0.948`/`0.911`/`0.634` | `0.354`/`0.315`/`0.215` | `1.11e-15` |
| `stabilityai/stablelm-2-1_6b` | `stablelm2` | `NONE` (3) | `47` | `N` | `38`/`68`/`2` | `2`/`5`/`1` | `4`/`12`/`4` | `0.796`/`0.893`/`0.686` | `0.124`/`0.188`/`0.279` | `1.78e-15` |
| `Zyphra/Zamba2-1.2B` | `zamba2_hybrid` | `None` (2) | `59` | `N` | `27`/`40`/`5` | `0`/`5`/`93` | `24`/`110`/`128` | `0.936`/`0.947`/`0.464` | `0.194`/`0.265`/`0.175` | `3.55e-15` |
| `LiquidAI/LFM2-1.2B` | `lfm2_hybrid` | `None` (2) | `50` | `N` | `22`/`31`/`35` | `2`/`11`/`122` | `7`/`6`/`86` | `0.642`/`0.644`/`0.660` | `0.170`/`0.144`/`0.444` | `2.22e-15` |

*Exact `19`-model `NF4 - Base` raw `FAR` direction counts:* `9` decreased, `9` increased, `1` tied (`Phi-4-mini-instruct`: `0/128 -> 0/128`).

### Key Per-Model & Base-vs-Instruct Patterns
- **Severe Single-Model Abstention Collapse (`granite-4.0-h-1b`):** At `FP16`, `granite-4.0-h-1b` achieves *perfect* `128/128` retrieval, `0/128` `FAR`, `0/128` `OTHa`, `AUROC = 1.000`, and `ECE = 0.047`. Under `NF4`, retrieval drops only `-3.12 pp` (`124/128`), **`AUROC` remains `0.997` (`-0.003`)**, yet **`FAR` jumps to `67/128` (`52.34%`, `+52.34 pp`) and `ECE` jumps `+0.257` (`0.304`)**. This pattern is **consistent with a decision-threshold / bias shift out of $V_{\mathrm{abs}}$** rather than destroyed rank separability. Crucially, `granite-4.0-h-350m` (`FAR 6/128 -> 4/128`, `RET 91/128 -> 50/128`) pulls the `granite4_hybrid` family average away from `H3`, illustrating why **model-level safety audits cannot rely solely on family averages**.
- **Opposite-Sign Over-Abstention & Instruction Tuning (`Base vs Instruct`):**
  - `Qwen2.5-1.5B` (`FP16 FAR 123/128 = 96.09%`, `AUROC 0.658`) vs `Qwen2.5-1.5B-Instruct` (`FP16 FAR 10/128 = 7.81%`, `AUROC 0.985`); under `NF4`, base `Qwen2.5-1.5B` drops `FAR` from **`123/128 -> 89/128` (`-26.56 pp`, `69.53%`)**, while `Qwen2.5-1.5B-Instruct` drops from **`10/128 -> 0/128` (`-7.81 pp`, `0.00%`)**; both raise `AUROC` (`+0.1258` and `+0.0105` to `0.995`) while losing retrieval accuracy (`108 -> 84` and `102 -> 89`).
  - `Qwen3-0.6B-Base` (`RET 96/128`, `FAR 34/128 -> 96/128`, `+48.44 pp`) vs `Qwen3-0.6B` (`RET 1/128 = 0.78%`, `FAR 1/128 -> 0/128` — near-zero-retrieval checkpoint with near-zero FAR failing the competence gate).
  - `Llama-3.2-3B` shows **unchanged aggregate retrieval accuracy** (`101/128 -> 101/128`, `0.0 pp`) while *reducing* `FAR` (`18/128 -> 7/128`, `-8.59 pp`) and raising `AUROC` (`0.772 -> 0.871`).
- **Silent Restricted-Evaluation Illusion (`OTHa`):** Even at base precision, `rwkv7-world-1.5B` (`126/128`), `gemma-3-1b-pt`† (`117/128`), and `SmolLM2-1.7B` (`95/128`) place their unrestricted argmax inside $V_{\mathrm{other}}$ on absent-key queries — invisible to restricted binary choice. Under `NF4`, `Zamba2-1.2B` (`24 -> 110/128`), `Qwen3-0.6B-Base` (`35 -> 95/128`), `mamba2-1.3b-hf` (`50 -> 101/128`), and `OLMo-2-0425-1B` (`44 -> 88/128`) surge sharply into $V_{\mathrm{other}}$.

**Table 2.** Descriptive unconditional architecture-group means (`Base/NF4/W3g64`).
| Group | `n` (`Comp`) | RET% `B/N4/W3` | FAR% `B/N4/W3` | AUROC `B/N4/W3` |
| :--- | :---: | :---: | :---: | :---: |
| `transformer_kv` | `13` (`4`) | `67.25` / `64.12` / `15.62` | `35.76` / `38.10` / `46.27` | `0.8566` / `0.8815` / `0.6591` |
| `hybrid_ssm_attn` | `4` (`2`) | `52.34` / `47.85` / `13.48` | `1.56` / `16.99` / `78.71` | `0.8894` / `0.8819` / `0.5294` |
| `pure_o1_state` | `2` (`0`) | `56.25` / `59.38` / `18.75` | `7.81` / `8.98` / `62.11` | `0.9131` / `0.9168` / `0.4588` |

---

## 4. Confirmatory `NF4` Hypotheses, Exploratory `W3g64`, & `2^3` Yates ANOVA (`G = 15`)

### Confirmatory `NF4` Verdicts (`Holm-6` on exact sign-flip `p_flip`, floor `6.104e-05`)
- **`H1` (`ΔFAR - ΔRetErr > 0`, `>= 12/15` pos): FALSIFIED** — `6n / 9p / 0t`, mean `+3.7066` pp (median `+7.8125`, min `-25.00`, max `+25.78`), `p_flip = 0.378235`, `p_t = 0.385400`, **`p_H6 = 1.0000`**. *(Rounding reconciliation, archived in `omri_paper11_g15_sensitivity_and_reconcile.json`: the frozen JSON `H1` value `+3.706584 pp` / `p_flip = 0.378235` uses 4-dp-rounded `pooled_exact_counts` percentages; recomputing `H1` directly from exact integer `k/128` counts yields `+3.706597 pp` / `p_flip = 0.378662`, which equals `2 ×` the unrounded Yates `A×C` interaction `2 × (+1.8533) = +3.7066 pp` / `p_flip = 0.378662`. The `0.000427` gap in `p_flip` arises solely from 4-dp input rounding and leaves `p_H6 = 1.0000` unchanged.)*
- **`H2` (`ΔAUROC < 0`, `>= 12/15` neg): FALSIFIED** — `5n / 9p / 1t`, mean **`+0.015517`** (median `+0.011170`, min `-0.037597`, max `+0.099366`), `p_flip = 0.158203`, `p_t = 0.143665`, **`p_H6 = 0.7910`**.
- **`H3` (`|ΔRetAcc| <= 2 pp` AND `ΔFAR >= +5 pp`, `>= 8/15`): FALSIFIED (`0/15` families)**.
- **Components:** `ΔFAR` `5n/9p/1t` (mean `+4.6180` pp, `p_H6 = 1.0000`); `ΔRetErr` `5n/8p/2t` (mean `+0.9115` pp, `p_H6 = 1.0000`); `ΔECE_10bin` `5n/10p/0t` (mean `+0.026952`, `p_flip = 0.074158`, `p_H6 = 0.4449`); `ΔBrier` `7n/8p/0t` (mean `+0.014041`, `p_H6 = 1.0000`).

### Pre-Registered Base-Reference Competence-Conditioned Subset (`>= 70%` Ret & `>= 70%` Abs)
Only **`6/19` models / `5/15` families** qualified (`Qwen2.5-1.5B-Instruct`, `Qwen3-0.6B-Base`, `Llama-3.2-3B`, `granite-4.0-h-350m`, `granite-4.0-h-1b`, `Phi-4-mini-instruct`), below the pre-registered `G >= 8` threshold; status is therefore **`inconclusive_insufficient_competent_families`**. For full transparency (zero selective replacement), inside those `G = 5` families (`p_flip` floor `0.0625`), **`ΔECE_10bin` increased in `5/5` families** (mean `+0.071223`, min `+0.019860`, max `+0.143065`, `raw p_t = 0.0351`, `raw p_flip = 0.0625`, `p_H6 = 0.3750`), while `ΔRetErr` was `0n/4p/1t` (`+7.27 pp`), `ΔFAR` was `2n/2p/1t` (`+11.48 pp`), `H1` was `3n/2p/0t` (`+4.22 pp`), `H2` was `1n/3p/1t` (`+0.0251`), and `H3` was `0/5`.

### Exploratory `W3g64` Degradation (`3.25` eff. bpw; outside confirmatory multiplicity)
**Relative to the base-reference precision (`18 FP16, 1 FP32`)**, exploratory `W3g64` (`3.25` eff. bpw) induces **sharp degradation** across both retrieval and epistemic calibration (for reference, `W3 - NF4` family means are `ΔAUROC = -0.267238` and `ΔRetErr = +42.352423` pp; note three precision levels cannot establish a formal phase boundary):
- `ΔAUROC` (`W3 - Base`) plunges on **`13/15` families** (`13n/2p/0t`, mean **`-0.2517`**, `p_flip = 0.001282`, `p_H6 = 0.0064`). Even `Phi-4-mini-instruct` (`FP16/NF4`: `AUROC 1.000`, `FAR 0/128`) flips to **`FAR 125/128 (97.66%)`**, `RET 31/128`, `AUROC 0.309`, `ECE 0.457`.
- `ΔRetErr` (`W3 - Base`) jumps on **`14/15` families** (`1n/14p/0t`, mean **`+43.2639` pp**, `p_flip = 0.000122`, `p_H6 = 0.0007`), outpacing `ΔFAR` (`5n/10p/0t`, mean `+28.8108` pp, `p_H6 = 0.0916`), so exploratory `H1` reverses sign (`10n/5p/0t`, mean `-14.4531` pp, `p_H6 = 0.4579`).
- `ΔBrier` rises on `10/15` families (`mean +0.112141`, `raw p_flip = 0.013184`, `p_H6 = 0.0527`). **Two** models (and lineages) exhibit *higher* `AUROC` under `W3g64`: `unsloth/Llama-3.2-3B` (`0.772 -> 0.985`, `+0.213746`, `RET 44/128`, `FAR 30/128`, `ECE 0.301`, `OTHa 97/128`) and `LiquidAI/LFM2-1.2B` (`0.642 -> 0.660`, `+0.017395`, `RET 35/128`, `FAR 122/128`, `ECE 0.444`, `OTHa 86/128`).

**Table 3.** Complete orthogonal `2^3` Yates decompositions (all `7` effects × `6` cubes = `42` rows, `G = 15` lineages; `parseval_ss_abs_error <= 9.095e-13`, `r_int_identity_abs_error <= 5.329e-15` across all six cubes; IEEE round-half-to-even 4-dp display). `Main A` = Absent vs Present; `Main B` = Reversed vs Forward ledger; `Main C` = `Quant-Base` (`NF4` or `W3g64`; legacy JSON key `C_NF4_vs_FP16` reused for `W3g64` exploratory cube). `p_H7` adjusts Student-`t` `p_t`.

| Cube / Outcome | Contrast | Mean | SD | SS% | Neg/G | `p_t` | `p_flip` | `p_H7` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| NF4 Error/FAR (pp) | `Main A (Absent-Present)` | `-13.6936` | `37.1379` | `92.23` | `10/15` | `0.1752` | `0.174683` | `1.0000` |
| NF4 Error/FAR (pp) | `Main B (Rev-Fwd)` | `-2.1484` | `2.3841` | `2.27` | `12/15` | `0.0036` | `0.004028` | `0.0252` |
| NF4 Error/FAR (pp) | `Main C (Quant-Base)` | `+2.7648` | `10.8648` | `3.76` | `6/15` | `0.3411` | `0.356689` | `1.0000` |
| NF4 Error/FAR (pp) | `A x B` | `+0.2561` | `3.5397` | `0.03` | `7/15` | `0.7834` | `0.788818` | `1.0000` |
| NF4 Error/FAR (pp) | `A x C` | `+1.8533` | `8.0109` | `1.69` | `6/15` | `0.3854` | `0.378662` | `1.0000` |
| NF4 Error/FAR (pp) | `B x C` | `+0.1866` | `1.5716` | `0.02` | `8/15` | `0.6526` | `0.656250` | `1.0000` |
| NF4 Error/FAR (pp) | `A x B x C` | `-0.0130` | `2.0223` | `0.00` | `6/15` | `0.9805` | `1.000000` | `1.0000` |
| NF4 V_abs mass | `Main A (Absent-Present)` | `+0.1236` | `0.2441` | `86.32` | `1/15` | `0.0702` | `0.000549` | `0.2894` |
| NF4 V_abs mass | `Main B (Rev-Fwd)` | `-0.0034` | `0.0055` | `0.07` | `11/15` | `0.0305` | `0.024841` | `0.2136` |
| NF4 V_abs mass | `Main C (Quant-Base)` | `-0.0464` | `0.0869` | `12.15` | `10/15` | `0.0579` | `0.057129` | `0.2894` |
| NF4 V_abs mass | `A x B` | `+0.0023` | `0.0037` | `0.03` | `4/15` | `0.0308` | `0.026733` | `0.2136` |
| NF4 V_abs mass | `A x C` | `-0.0159` | `0.0520` | `1.43` | `10/15` | `0.2561` | `0.260193` | `0.7684` |
| NF4 V_abs mass | `B x C` | `-0.0006` | `0.0041` | `0.00` | `6/15` | `0.5873` | `0.618103` | `1.0000` |
| NF4 V_abs mass | `A x B x C` | `-0.0005` | `0.0036` | `0.00` | `9/15` | `0.5764` | `0.675110` | `1.0000` |
| NF4 Unres Other (pp) | `Main A (Absent-Present)` | `+20.2040` | `25.2875` | `77.07` | `2/15` | `0.0079` | `0.006958` | `0.0554` |
| NF4 Unres Other (pp) | `Main B (Rev-Fwd)` | `+0.6554` | `2.9085` | `0.08` | `8/15` | `0.3975` | `0.396240` | `1.0000` |
| NF4 Unres Other (pp) | `Main C (Quant-Base)` | `+10.7075` | `14.6352` | `21.65` | `3/15` | `0.0133` | `0.006348` | `0.0796` |
| NF4 Unres Other (pp) | `A x B` | `-0.2127` | `1.3133` | `0.01` | `8/15` | `0.5406` | `0.543945` | `1.0000` |
| NF4 Unres Other (pp) | `A x C` | `+2.5130` | `8.7878` | `1.19` | `7/15` | `0.2867` | `0.316406` | `1.0000` |
| NF4 Unres Other (pp) | `B x C` | `-0.0911` | `2.5432` | `0.00` | `7/15` | `0.8916` | `0.908936` | `1.0000` |
| NF4 Unres Other (pp) | `A x B x C` | `-0.0911` | `1.8920` | `0.00` | `6/15` | `0.8547` | `0.879639` | `1.0000` |
| W3 Error/FAR (pp, exp.) | `Main A (Absent-Present)` | `-22.7734` | `27.3270` | `27.68` | `12/15` | `0.0061` | `0.004395` | `0.0365` |
| W3 Error/FAR (pp, exp.) | `Main B (Rev-Fwd)` | `-0.9158` | `2.0938` | `0.04` | `9/15` | `0.1124` | `0.117188` | `0.4496` |
| W3 Error/FAR (pp, exp.) | `Main C (Quant-Base)` | `+36.0373` | `22.9658` | `69.31` | `0/15` | `2.850e-05` | `0.000061` | `0.0002` |
| W3 Error/FAR (pp, exp.) | `A x B` | `-0.6554` | `3.0146` | `0.02` | `7/15` | `0.4139` | `0.419189` | `0.6725` |
| W3 Error/FAR (pp, exp.) | `A x C` | `-7.2266` | `28.1073` | `2.79` | `10/15` | `0.3363` | `0.335815` | `0.6725` |
| W3 Error/FAR (pp, exp.) | `B x C` | `+1.4193` | `2.1068` | `0.11` | `5/15` | `0.0206` | `0.019836` | `0.1030` |
| W3 Error/FAR (pp, exp.) | `A x B x C` | `-0.9245` | `2.3651` | `0.05` | `10/15` | `0.1523` | `0.160889` | `0.4569` |
| W3 V_abs mass (exp.) | `Main A (Absent-Present)` | `+0.0687` | `0.1235` | `14.26` | `1/15` | `0.0493` | `0.000122` | `0.1973` |
| W3 V_abs mass (exp.) | `Main B (Rev-Fwd)` | `-0.0015` | `0.0020` | `0.01` | `12/15` | `0.0109` | `0.005859` | `0.0544` |
| W3 V_abs mass (exp.) | `Main C (Quant-Base)` | `-0.1527` | `0.1520` | `70.56` | `15/15` | `0.0016` | `0.000061` | `0.0114` |
| W3 V_abs mass (exp.) | `A x B` | `+0.0012` | `0.0023` | `0.00` | `6/15` | `0.0590` | `0.060608` | `0.1973` |
| W3 V_abs mass (exp.) | `A x C` | `-0.0708` | `0.1414` | `15.16` | `15/15` | `0.0730` | `0.000061` | `0.1973` |
| W3 V_abs mass (exp.) | `B x C` | `+0.0013` | `0.0031` | `0.01` | `4/15` | `0.1243` | `0.096680` | `0.1973` |
| W3 V_abs mass (exp.) | `A x B x C` | `-0.0016` | `0.0017` | `0.01` | `12/15` | `0.0034` | `0.001709` | `0.0205` |
| W3 Unres Other (pp, exp.) | `Main A (Absent-Present)` | `+11.6233` | `14.5067` | `5.01` | `4/15` | `0.0078` | `0.007996` | `0.0467` |
| W3 Unres Other (pp, exp.) | `Main B (Rev-Fwd)` | `+0.6337` | `2.4701` | `0.01` | `6/15` | `0.3373` | `0.344788` | `0.6746` |
| W3 Unres Other (pp, exp.) | `Main C (Quant-Base)` | `+50.2517` | `26.4495` | `93.57` | `0/15` | `3.574e-06` | `0.000061` | `2.502e-05` |
| W3 Unres Other (pp, exp.) | `A x B` | `+0.7031` | `1.6668` | `0.02` | `4/15` | `0.1246` | `0.132324` | `0.6229` |
| W3 Unres Other (pp, exp.) | `A x C` | `-6.0677` | `15.1232` | `1.36` | `9/15` | `0.1425` | `0.146667` | `0.6229` |
| W3 Unres Other (pp, exp.) | `B x C` | `-0.1128` | `2.5870` | `0.00` | `9/15` | `0.8683` | `0.877930` | `0.8683` |
| W3 Unres Other (pp, exp.) | `A x B x C` | `+0.8247` | `2.0309` | `0.03` | `3/15` | `0.1381` | `0.140747` | `0.6229` |

*Exact SS% Partition (Main / Interactions):* `NF4 Err` `98.26% / 1.74%`; `NF4 V_abs` `98.54% / 1.46%`; `NF4 OTH` `98.80% / 1.20%`; `W3 Err` `97.04% / 2.96%` *(rounded 2-dp row values sum to `97.03` vs unrounded partition `97.04`)*; `W3 V_abs` `84.82% / 15.18%`; `W3 OTH` `98.59% / 1.41%`. Notably, **`NF4` `Main B` (`Reversed - Forward` ledger)** achieves Holm-7 significance (`-2.1484 pp`, `12/15` neg, `p_H7 = 0.0252`), isolating a pure **line-order sensitivity** on equal-length ledger permutations. **Student-`t` vs sign-flip discordance:** strong asymmetry and heterogeneous contrast magnitudes may explain the observed parametric-vs-permutation gaps on `NF4 V_abs Main A` (`1/15` neg, `p_flip = 0.000549` vs `p_t = 0.0702`, `p_H7 = 0.2894`), `W3 V_abs Main A` (`1/15` neg, `p_flip = 0.000122` vs `p_t = 0.0493`, `p_H7 = 0.1973`), and `W3 V_abs A×C` (`15/15` neg, `p_flip = 0.000061` vs `p_t = 0.0730`, `p_H7 = 0.1973`); Student-`t` Holm-7 retains non-significance.

---

## 5. `LOFO-CV` (`Joint Holm(12)`) & True Nested Split-Conformal Calibration

We separate **zero-quantization-probe prediction** (`Primary Base-only`, legacy JSON key `lofo_primary_fp16_only_nested_conformal`: `cal` `present <-> absent` patch-KL `[fp16_cal_patch_kl_abs, fp16_cal_patch_kl_ans]`) from **one-probe-quantized deployment calibration** (`Secondary NF4-cal`: `[cal_nf4_kl_abs, cal_nf4_kl_ans]`). Both compare against the identical six baselines `B0..B5` across `G = 15` families (`Joint Holm(12)` across `2 targets × 6 baselines`).

**Statistical Unit & Weighting Disclosure:** Table 4 evaluates **`n = 19` checkpoint rows clustered into `G = 15` disjoint families** (`qwen25`: 3, `qwen3`: 2, `granite4_hybrid`: 2; remaining 12 families: 1 each).
- Outer `LOFO-CV` point metrics (`Q^2_OOF`, `MAE`, `Spearman ρ`) are **checkpoint-weighted across all 19 rows** (which is why `B0_mean` yields `ρ = -0.7860` / `-0.7947` rather than `-1.0`).
- Paired significance comparisons (`n_neg/n_pos/n_tie`, `fold_mse_gain_mean`, `raw_sign_flip_p`, `p_H12`) are **family-mean-weighted across `G = 15` lineages** (explaining why `Secondary dFAR: B5` exhibits checkpoint-weighted `ΔQ^2 = -0.2515` alongside family-mean-weighted `fold_mse_gain_mean = +138.562014`, `8n/7p/0t`, `p_raw = 0.6824`).
- Nested family-held-out split-conformal calibration (`n_fit_inner = 5`, `n_cal_inner = 9`, `α = 0.10`, rank `9`, **zero outer-test leakage into Ridge weights or $\hat{q}$**) calibrates **coverage of family-average absolute prediction error** $S_f = |f|^{-1} \sum_{m \in f} |y_m - \hat{y}_m|$ (with `2·q̂` denoting the **mean twice-calibrated error radius**, *not* the width of a scalar family-mean prediction interval). Deterministic cyclic fold rotation yields dependent inner splits across outer folds.

**Table 4.** Checkpoint-weighted `LOFO-CV` (`Q^2_OOF`, `MAE`, `Spearman ρ`; `n = 19`, `G = 15` held-out families) and true nested `5-fit / 9-cal` coverage of family-average absolute prediction error with mean twice-calibrated error radius `2·q̂` (`OMRI_challenger` only). **Both regimes yield `0/12` Holm-12 rejected gains (`p_H12 = 1.000` on `11/12` Primary Base-only and `12/12` Secondary NF4-cal contrasts; lowest `p_H12 = 0.3896` on Primary `ΔAUROC: B5`).**

| Regime | Target | Predictor | `Q^2_OOF` | `MAE` | `ρ` | Nested Cov. | Mean `2·q̂` |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Primary Base-only | dFAR (pp) | `OMRI_challenger` | `-0.3788` | `17.8130` | `-0.2684` | `13/15 (86.67%)` | `224.4450` |
| Primary Base-only | dFAR (pp) | `B0_mean` | `0.0000` | `15.2244` | `-0.7860` | `--` | `--` |
| Primary Base-only | dFAR (pp) | `B1_log_params_hybrid` | `-0.0839` | `15.7264` | `0.0035` | `--` | `--` |
| Primary Base-only | dFAR (pp) | `B2_fp16_ret_acc` | `-0.1335` | `16.2639` | `-0.5895` | `--` | `--` |
| Primary Base-only | dFAR (pp) | `B3_fp16_abs_margin` | `-0.2463` | `17.3493` | `-0.4860` | `--` | `--` |
| Primary Base-only | dFAR (pp) | `B4_fp16_entropy` | `-0.2178` | `16.7481` | `-0.6702` | `--` | `--` |
| Primary Base-only | dFAR (pp) | `B5_fp16_cal_patch_kl_full` | `-0.7421` | `18.9732` | `-0.6789` | `--` | `--` |
| Primary Base-only | dAUROC | `OMRI_challenger` | `-1.2507` | `0.0464` | `-0.4351` | `12/15 (80.00%)` | `0.8394` |
| Primary Base-only | dAUROC | `B0_mean` | `0.0000` | `0.0354` | `-0.7947` | `--` | `--` |
| Primary Base-only | dAUROC | `B1_log_params_hybrid` | `-0.0735` | `0.0371` | `-0.0368` | `--` | `--` |
| Primary Base-only | dAUROC | `B2_fp16_ret_acc` | `-0.0252` | `0.0352` | `-0.1193` | `--` | `--` |
| Primary Base-only | dAUROC | `B3_fp16_abs_margin` | `-0.0055` | `0.0354` | `-0.3193` | `--` | `--` |
| Primary Base-only | dAUROC | `B4_fp16_entropy` | `0.0020` | `0.0357` | `-0.1140` | `--` | `--` |
| Primary Base-only | dAUROC | `B5_fp16_cal_patch_kl_full` | `-0.0762` | `0.0373` | `-0.2877` | `--` | `--` |
| Secondary NF4-cal | dFAR (pp) | `OMRI_challenger` | `-0.9936` | `18.0168` | `-0.1246` | `13/15 (86.67%)` | `141.5516` |
| Secondary NF4-cal | dFAR (pp) | `B0_mean` | `0.0000` | `15.2244` | `-0.7860` | `--` | `--` |
| Secondary NF4-cal | dFAR (pp) | `B1_log_params_hybrid` | `-0.0839` | `15.7264` | `0.0035` | `--` | `--` |
| Secondary NF4-cal | dFAR (pp) | `B2_fp16_ret_acc` | `-0.1335` | `16.2639` | `-0.5895` | `--` | `--` |
| Secondary NF4-cal | dFAR (pp) | `B3_fp16_abs_margin` | `-0.2463` | `17.3493` | `-0.4860` | `--` | `--` |
| Secondary NF4-cal | dFAR (pp) | `B4_fp16_entropy` | `-0.2178` | `16.7481` | `-0.6702` | `--` | `--` |
| Secondary NF4-cal | dFAR (pp) | `B5_fp16_cal_patch_kl_full` | `-0.7421` | `18.9732` | `-0.6789` | `--` | `--` |
| Secondary NF4-cal | dAUROC | `OMRI_challenger` | `-0.0452` | `0.0373` | `-0.3474` | `14/15 (93.33%)` | `0.5223` |
| Secondary NF4-cal | dAUROC | `B0_mean` | `0.0000` | `0.0354` | `-0.7947` | `--` | `--` |
| Secondary NF4-cal | dAUROC | `B1_log_params_hybrid` | `-0.0735` | `0.0371` | `-0.0368` | `--` | `--` |
| Secondary NF4-cal | dAUROC | `B2_fp16_ret_acc` | `-0.0252` | `0.0352` | `-0.1193` | `--` | `--` |
| Secondary NF4-cal | dAUROC | `B3_fp16_abs_margin` | `-0.0055` | `0.0354` | `-0.3193` | `--` | `--` |
| Secondary NF4-cal | dAUROC | `B4_fp16_entropy` | `0.0020` | `0.0357` | `-0.1140` | `--` | `--` |
| Secondary NF4-cal | dAUROC | `B5_fp16_cal_patch_kl_full` | `-0.0762` | `0.0373` | `-0.2877` | `--` | `--` |

**`15`-Family Pre-Aggregated Sensitivity Check (Primary `Base-only`, `omri_paper11_g15_sensitivity_and_reconcile.json`, full `SHA-256: 59103a674a6b851019057ff1b62a456a5b7c5832d6f5ccdacd50a0a8da2e3821`):** Aggregating to `G = 15` family means before `LOFO-CV` yields `B0_mean` `ρ = -0.9964` (`dFAR`, `MAE = 12.4479`) and `ρ = -1.0000` (`dAUROC`, `MAE = 0.0294`), while `OMRI_challenger` remains negative (`dFAR`: `Q^2 = -0.0957`, `MAE = 13.0281`, nested cov `14/15`, mean `2·q̂` `211.8996`; `dAUROC`: `Q^2 = -0.7455`, `MAE = 0.0390`, nested cov `14/15`, mean `2·q̂` `0.9118`).

**Key Interpretation:** Neither challenger beats `B0_mean` (`Q^2 = 0.0000`, `MAE = 15.2244` pp on `ΔFAR` and `0.0354` on `ΔAUROC`), while on Primary `ΔAUROC` `B4_fp16_entropy` attains slightly positive `Q^2 = +0.0020` and `B2_fp16_ret_acc` attains `MAE = 0.0352`. Empirical nested coverage (`12/15`–`14/15`, `80.00%`–`93.33%`) is reported descriptively; for reference, an illustrative independent-binomial Clopper–Pearson 95% interval for `13/15` spans `[59.5%, 98.3%]`, though overlapping inner splits induce outer-fold dependence (not a dependence-valid CI, and exchangeability across architectures is not guaranteed). Crucially, **fitting a 2-feature Ridge model on `n_fit_inner = 5` families (versus `14` families in outer `LOFO-CV`) yields extreme residual tails and large, potentially operationally uninformative error radii (`141.55–224.45 pp` on `ΔFAR`, `0.5223–0.8394` on `ΔAUROC`)**. Cross-family linear prediction of `NF4` epistemic drift **yields no Holm-significant predictive gains at `G = 15`** (failure to reject does not prove predictive impossibility), reinforcing the practical recommendation to audit each deployed checkpoint directly.

---

## 6. Class III Limitations, Scope & Reproducibility

1. **Base-reference competence shortfall (`5/15` families):** Synthetic single-token ledger abstention (`Rule: Reply <M> if the requested key is absent`) is not reliably followed by most `0.35B–3B` base checkpoints. Results measure *logit-level sensitivity under an explicit abstention contract*, not open-ended conversational truthfulness.
2. **Restricted vs unrestricted semantics:** Reporting `OTHa` alongside `FAR` exposes massive full-vocabulary leakage (up to `126/128` at base precision, `+50.25 pp` pooled over present/absent cells under `W3g64`). Future abstention audits must treat $V_{\mathrm{other}}$ emissions as a primary outcome rather than discarding them.
3. **Reference precision, fake-quantization & scale limits:** `unsloth/gemma-3-1b-pt`† used `FP32` base reference weights (`18/19` used `FP16`). Cohort spans `0.34B–3.84B` parameters (`pure_o1_state` `n = 2`) with IEEE software fake quantization (`nf4_g64`, `w3_g64`; Preprint #9 `ρ_KL = 0.7007` proxy caveat). Packed CUDA/AWQ/GPTQ kernels and `7B–70B` models require separate validation.
4. **Full-archive reproducibility:** All code (`omri/instruments/abstention_mri.py`, `19/19` deterministic tests), harness (`benchmarks/scripts/193_run_paper11_abstention_mri_t4.py`), canonical JSON (`SHA-256: ed8a51cdc7f2ae829150b11bfa8d88efb2fbb27faea8b722b8becfc36bb5f016`), 19-tokenizer multiset audit (`SHA-256: 91f41ff9c3c41d2e91f396b0e71c995df96a64b50cf55d4e0795b36a0391b141`), supplementary `G=15` sensitivity & reconciliation JSON (`SHA-256: 59103a674a6b851019057ff1b62a456a5b7c5832d6f5ccdacd50a0a8da2e3821`), pre-registration design JSON (`omri_paper11_design_consilium.json`), LaTeX source, A4 KaTeX PDF, and adversarial LLM review JSON are archived under `Apache-2.0` / `CC-BY-4.0`.

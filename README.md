# `OMRI` (`Open LLM MRI`) v1.2.5 — Full 22-Module Mechanistic LLM MRI (`Preprints #1–#19`), `OMRI-SCRIPT-SALIENT-2X2`, `OMRI-MULTILINGUAL` (`v2`), `OMRI-ISOLATED-RECENT-SWEEP`, `KVCACHE-PACKED-INT4`, Forensics, Auto-Slim, Transplant, Honest Atlas, SARIF CI Gate & MCP Suite

[![CI](https://github.com/a-rk-on/omri/actions/workflows/ci.yml/badge.svg)](https://github.com/a-rk-on/omri/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/badge/PyPI-omri%3D%3D1.2.5-blue)](https://pypi.org/project/omri/1.2.5/)
[![crates.io](https://img.shields.io/badge/crates.io-omri%3D%3D1.2.5-orange)](https://crates.io/crates/omri)
[![CERN Zenodo DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25618440.svg)](https://doi.org/10.5281/zenodo.25618440)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-green.svg)](LICENSE)

> **`Science ≈ Result(Criticism) | Honesty, Reproducibility, Openness`**  
> **Website:** https://a-rk-on.github.io/#section-omri · **Concept DOI (latest):** [`10.5281/zenodo.25320884`](https://doi.org/10.5281/zenodo.25320884) · **Pinned Version DOI:** [`10.5281/zenodo.25618440`](https://doi.org/10.5281/zenodo.25618440) (`v1.2.5`)

---

## What's New in `OMRI v1.2.5` (`55` Python Modules, `22` Instrument Modules, `21` Binary CI Gates, Pure `NumPy` Core)

- **`OMRI-SCRIPT-SALIENT-2X2` (Preprint #19 — `omri.instruments.script_salient_mri`, `--script-salient-mri`, `--script-salient-jsonl`):**
  - Resolves both open methodological gaps from Preprint #18: (1) visually non-homoglyph newline-isolated `n_tok == 1` pools (`LATIN_NON_HOMOGLYPH`, `CYRILLIC_NON_HOMOGLYPH`, `CJK_NON_HOMOGLYPH`, excluding 22 of 52 ASCII letters: 13 uppercase incl. Ukrainian/Belarusian `І` + 9 lowercase) with balanced 4-shot `[Lat_0, Nat_0, Lat_1, Nat_1]` ICL headers enforcing **exact cross-script `Hamming == 1` and `dL == 0`** within each context (`EN × RU` primary + `EN × ZH` overlapping-cohort secondary replication, 10/13 lineages), and (2) prerequisite non-inferential **Hook (`Q`-blocked `FP32`) vs Native `eager` H2O keep-set fidelity audit** across `18` finite KV models (`GQA`, `MHA`, `MQA`, `MHA_ALiBi`, `GQA_Softcap_SWA`, `GQA_SWA`) with automatic native-`eager`/`eager_h1` fallback.
  - Evaluated across **`20` open-weight models** (`16` distinct primary full-KV lineages + `4` controls) on a **100% zero-offload single-provider Colab `Tesla T4 (sm_75)` fleet** (`1` shared `pip_freeze_sha256`, `0` transformer layers & `0` bytes offloaded to CPU, `19/19` in-situ `torch.profiler` traces), testing `H1_D_retain_h2o502`, `H2_D_kl_h2o502`, and `H3_D_kl_packed_int4` (real bit-packed `uint8` `PackedInt4LayerState`) alongside item-level OLS `context × (embed_l2_norm, key_proj_l0_norm, token_id_rank_norm)` residualization and shared L2-norm overlap matching.
- **Full Suite Integration & Canonical Test Suite (`28/28 OK` / `77/77` Full Repo):**
  - Integrated `script_salient_mri` across `ScanConfig`, `synthesize_unified_omri_report` (`21` binary CI gates), `Diff v2` (`SCRIPT_SALIENT_EVICTION_DRIFT`), `HTML5 Atlas` Section 8 (`#9–#19`), `evaluate_omri_ci_policy_gate` (`min_script_salient_hook_jaccard`), and `stdio MCP` (`7` tools, `22` instruments).
  - Promoted `upcast_report_to_v125` (retaining `v124..v106` aliases) and added `test_28_v1_2_5_script_salient_2x2_and_hook_fidelity`.

---

## Quickstart (`pip`, `cargo`, `GitHub Action` & `MCP`)

```bash
pip install "omri[scan]==1.2.5"
omri --model Qwen/Qwen3-4B --dtype float16 --quant-v2 --multilingual-mri --script-salient-mri --out mri.json --out-html atlas.html
omri --mode check --after-json mri.json --policy examples/ci_policy_example.json --format sarif --out gate.sarif
cargo install omri --version "=1.2.5"
```

---

## Standalone CERN Zenodo Preprint DOIs (`#1 – #19`, `CC-BY-4.0`)

> **Publication Status Disclosure:** All nineteen papers below are **self-deposited scientific preprints** (`CC-BY-4.0` manuscripts/datasets, `Apache-2.0` software) audited by multi-model adversarial LLM Consilium rounds and reproducible binary CI gates; they have **not** undergone external academic journal or conference peer review.

| # | Code | Preprint DOI | Software Archive DOI |
| :---: | :--- | :---: | :---: |
| **19** | `OMRI-SCRIPT-SALIENT-2X2` (`v1.2.5`) | [`10.5281/zenodo.25618457`](https://doi.org/10.5281/zenodo.25618457) (Concept [`10.5281/zenodo.25618456`](https://doi.org/10.5281/zenodo.25618456)) | [`10.5281/zenodo.25618440`](https://doi.org/10.5281/zenodo.25618440) |
| **18** | `OMRI-MULTILINGUAL` (`v1.2.4` / `v2`) | [`10.5281/zenodo.25613791`](https://doi.org/10.5281/zenodo.25613791) | [`10.5281/zenodo.25613752`](https://doi.org/10.5281/zenodo.25613752) |
| **17** | `OMRI-ISOLATED-RECENT-SWEEP` (`v1.2.2`) | [`10.5281/zenodo.25584636`](https://doi.org/10.5281/zenodo.25584636) | [`10.5281/zenodo.25584617`](https://doi.org/10.5281/zenodo.25584617) |
| **16** | `OMRI-KVCACHE-PACKED-INT4` (`v1.2.1`) | [`10.5281/zenodo.25575563`](https://doi.org/10.5281/zenodo.25575563) | [`10.5281/zenodo.25572410`](https://doi.org/10.5281/zenodo.25572410) |
| **15** | `OMRI-EVICT-RETENTION-LOG` (`v1.2.0`) | [`10.5281/zenodo.25577490`](https://doi.org/10.5281/zenodo.25577490) | [`10.5281/zenodo.25550992`](https://doi.org/10.5281/zenodo.25550992) |
| **14** | `OMRI-KVCACHE-CONFIRM-7B` (`v1.1.9`) | [`10.5281/zenodo.25577345`](https://doi.org/10.5281/zenodo.25577345) | [`10.5281/zenodo.25509404`](https://doi.org/10.5281/zenodo.25509404) |
| **13** | `OMRI-KVCACHE-COMPETENT-2K` (`v1.1.8`) | [`10.5281/zenodo.25577109`](https://doi.org/10.5281/zenodo.25577109) | [`10.5281/zenodo.25487056`](https://doi.org/10.5281/zenodo.25487056) |
| **12** | `OMRI-KVCACHE-FRACTURE` (`v1.1.7`) | [`10.5281/zenodo.25576978`](https://doi.org/10.5281/zenodo.25576978) | [`10.5281/zenodo.25478027`](https://doi.org/10.5281/zenodo.25478027) |
| **11** | `OMRI-ABSTENTION` (`v1.1.6`) | [`10.5281/zenodo.25576755`](https://doi.org/10.5281/zenodo.25576755) | [`10.5281/zenodo.25473508`](https://doi.org/10.5281/zenodo.25473508) |
| **10** | `OMRI-MULTITURN` (`v1.1.5`) | [`10.5281/zenodo.25576734`](https://doi.org/10.5281/zenodo.25576734) | [`10.5281/zenodo.25438902`](https://doi.org/10.5281/zenodo.25438902) |
| **9** | `OMRI-QUANT v2` (`v1.1.4`) | [`10.5281/zenodo.25576668`](https://doi.org/10.5281/zenodo.25576668) | [`10.5281/zenodo.25433861`](https://doi.org/10.5281/zenodo.25433861) |
| **8** | `OMRI-QUANT / CI` (`v1.1.1`) | [`10.5281/zenodo.25576484`](https://doi.org/10.5281/zenodo.25576484) | [`10.5281/zenodo.25387173`](https://doi.org/10.5281/zenodo.25387173) |
| **7** | `OMRI-AGENT` (`v1.1.1`) | [`10.5281/zenodo.25576418`](https://doi.org/10.5281/zenodo.25576418) | [`10.5281/zenodo.25387173`](https://doi.org/10.5281/zenodo.25387173) |
| **6** | `OMRI-COT` (`v1.1.1`) | [`10.5281/zenodo.25576324`](https://doi.org/10.5281/zenodo.25576324) | [`10.5281/zenodo.25387173`](https://doi.org/10.5281/zenodo.25387173) |
| **5** | `OMRI-RK` (`v1.1.0`) | [`10.5281/zenodo.25576230`](https://doi.org/10.5281/zenodo.25576230) | [`10.5281/zenodo.25372912`](https://doi.org/10.5281/zenodo.25372912) |
| **4** | `OMRI-FA` (`v1.1.0`) | [`10.5281/zenodo.25576121`](https://doi.org/10.5281/zenodo.25576121) | [`10.5281/zenodo.25372912`](https://doi.org/10.5281/zenodo.25372912) |
| **3** | `OMRI-TK` (`v1.1.0`) | [`10.5281/zenodo.25575934`](https://doi.org/10.5281/zenodo.25575934) | [`10.5281/zenodo.25372912`](https://doi.org/10.5281/zenodo.25372912) |
| **2** | `OMRI-KV` (`v1.0.5`) | [`10.5281/zenodo.25321394`](https://doi.org/10.5281/zenodo.25321394) | [`10.5281/zenodo.25320885`](https://doi.org/10.5281/zenodo.25320885) |
| **1** | `Layer MRI` (`v1.0.5`) | [`10.5281/zenodo.25321036`](https://doi.org/10.5281/zenodo.25321036) | [`10.5281/zenodo.25320885`](https://doi.org/10.5281/zenodo.25320885) |

Released `2026-12-25 UTC` by **Mike Mantush** ([ORCID `0009-0004-8539-6661`](https://orcid.org/0009-0004-8539-6661)), **Arkon Research**.

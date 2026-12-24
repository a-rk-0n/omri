# `OMRI` (`Open LLM MRI`) v1.2.4 — Full 21-Module Mechanistic LLM MRI (`Preprints #1–#18`), `OMRI-MULTILINGUAL` (`v2`), `OMRI-ISOLATED-RECENT-SWEEP`, `KVCACHE-PACKED-INT4`, Forensics, Auto-Slim, Transplant, Honest Atlas, SARIF CI Gate & MCP Suite

[![CI](https://github.com/a-rk-on/omri/actions/workflows/ci.yml/badge.svg)](https://github.com/a-rk-on/omri/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/badge/PyPI-omri%3D%3D1.2.4-blue)](https://pypi.org/project/omri/1.2.4/)
[![crates.io](https://img.shields.io/badge/crates.io-omri%3D%3D1.2.4-orange)](https://crates.io/crates/omri)
[![CERN Zenodo DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25592679.svg)](https://doi.org/10.5281/zenodo.25592679)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-green.svg)](LICENSE)

> **`Science ≈ Result(Criticism) | Honesty, Reproducibility, Openness`**  
> **Website:** https://a-rk-on.github.io/#section-omri · **Concept DOI (latest):** [`10.5281/zenodo.25320884`](https://doi.org/10.5281/zenodo.25320884) · **Pinned Version DOI:** [`10.5281/zenodo.25592679`](https://doi.org/10.5281/zenodo.25592679) (`v1.2.3` pinned; `v1.2.4` Zenodo DOI minting)

---

## What's New in `OMRI v1.2.4` (`54` Python Modules, `21` Instrument Modules, Pure `NumPy` Core)

- **End-to-End Suite Audit & `OMRI-MULTILINGUAL` (`v2`, Preprint #18) Non-ASCII Tokenizer Integrity Recalculation:**
  - Added `verify_multilingual_tokenizer_integrity` in `omri.instruments.multilingual_mri` (verifying 5-language `EN/RU/ZH/DE/FR` non-ASCII non-stripping & decode roundtrip) and recalculated `deepseek-ai/deepseek-llm-7b-chat` via pre-installed Rust `tokenizers.Tokenizer.from_file(tokenizer.json)` after detecting silent non-ASCII stripping in `transformers 5.20.2` `LlamaTokenizerFast` (`19` models on a **100% homogeneous Colab `Tesla T4 (sm_75)` fleet**, `1` shared `pip_freeze_sha256`, `18/18` in-situ `torch.profiler` traces, `0` transformer layers offloaded, `n=15` across all 5 languages in native-script controls, Regime B identity `max err = 4.441e-16`).
- **Live Single-Session Execution Across All `21` Modules (`#1–#18` Unified):**
  - Full live single-session scans in `run_quant_v2_mri_suite` (`--quant-v2` 2-player Shapley operator decomposition with `0.0` restore drift), `run_kv_confirm_7b_mri_suite`, `run_evict_retention_mri_suite` (3D `BLOOM` + 4D attention reduction), `run_isolated_recent_mri_suite` (4-arm disjoint `2x2`), and `run_multilingual_mri_suite`, integrated end-to-end into `ScanConfig`, `synthesize_unified_omri_report`, `Diff v2`, `HTML5 Atlas` Section 8, `evaluate_omri_ci_policy_gate`, and `stdio MCP` (`7` tools, `21` instruments).
  - Fixed `crates.io` `open-llm-mri` binary/lib co-installation collision (`open_llm_mri` lib + `open-llm-mri` bin).
- **Canonical Test Suite (`27/27 OK` / `75/75` Full Repo):** adds `test_27_v1_2_4_audit_fixes_full_integration` + `upcast_report_to_v124` (retaining `v123..v106` aliases).

---

## Quickstart (`pip`, `cargo`, `GitHub Action` & `MCP`)

```bash
pip install "omri[scan]==1.2.4"
omri --model Qwen/Qwen3-4B --dtype float16 --quant-v2 --multilingual-mri --out mri.json --out-html atlas.html
omri --mode check --after-json mri.json --policy examples/ci_policy_example.json --format sarif --out gate.sarif
cargo install omri --version "=1.2.4"
```

---

## Standalone CERN Zenodo Preprint DOIs (`#1 – #18`, `CC-BY-4.0`)

> **Publication Status Disclosure:** All eighteen papers below are **self-deposited scientific preprints** (`CC-BY-4.0` manuscripts/datasets, `Apache-2.0` software) audited by multi-model adversarial LLM Consilium rounds and reproducible binary CI gates; they have **not** undergone external academic journal or conference peer review.

| # | Code | Preprint DOI | Software Archive DOI |
| :---: | :--- | :---: | :---: |
| **18** | `OMRI-MULTILINGUAL` (`v1.2.4` / `v2`) | Minting `v2` (`1.2.4`) under Concept [`10.5281/zenodo.25592761`](https://doi.org/10.5281/zenodo.25592761) (`v1`: [`10.5281/zenodo.25592762`](https://doi.org/10.5281/zenodo.25592762)) | [`10.5281/zenodo.25592679`](https://doi.org/10.5281/zenodo.25592679) |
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

Released `2026-12-24 UTC` by **Mike Mantush** ([ORCID `0009-0004-8539-6661`](https://orcid.org/0009-0004-8539-6661)), **Arkon Research**.

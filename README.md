# `OMRI` (`Open LLM MRI`) v1.2.3 — Full Mechanistic LLM MRI, `OMRI-MULTILINGUAL`, `OMRI-ISOLATED-RECENT-SWEEP`, `KVCACHE-PACKED-INT4`, `EVICT-RETENTION-LOG`, Forensics, Auto-Slim, Transplant, Honest Atlas, SARIF CI Gate & MCP Suite

[![CI](https://github.com/a-rk-on/omri/actions/workflows/ci.yml/badge.svg)](https://github.com/a-rk-on/omri/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/badge/PyPI-omri%3D%3D1.2.3-blue)](https://pypi.org/project/omri/1.2.3/)
[![crates.io](https://img.shields.io/badge/crates.io-omri%3D%3D1.2.3-orange)](https://crates.io/crates/omri)
[![CERN Zenodo DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25584617.svg)](https://doi.org/10.5281/zenodo.25584617)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-green.svg)](LICENSE)

> **`Science ≈ Result(Criticism) | Honesty, Reproducibility, Openness`**  
> **Website:** https://a-rk-on.github.io/#section-omri · **Concept DOI (latest):** [`10.5281/zenodo.25320884`](https://doi.org/10.5281/zenodo.25320884) · **Pinned Version DOI:** [`10.5281/zenodo.25584617`](https://doi.org/10.5281/zenodo.25584617) (`v1.2.2` pinned; `v1.2.3` Zenodo DOI minting)

---

## What's New in `OMRI v1.2.3` (`54` Python Modules, Pure `NumPy` Core)

- **`omri.instruments.multilingual_mri` (Preprint #18: `OMRI-MULTILINGUAL`):**
  - Cross-lingual (`EN/RU/ZH/DE/FR`) KV-cache eviction & quantization suite on a **100% homogeneous Colab `Tesla T4 (sm_75)` fleet** (`19` models, `1` unique `pip_freeze_sha256`, `18/18` in-situ `torch.profiler` traces, `0` transformer layers offloaded, `0` cross-build proxies).
  - Exact algebraic fertility decomposition `Phi_total = Lambda_len + R_B` (`max err = 4.441e-16`), in-situ non-lexical ASCII single-token pool after `": "`, per-layer `fact_span` & `value_tok` H2O rank telemetry (exploratory, consistent with a script-switch salience hypothesis — not causally isolated), native-script multi-token `ΔNLL/tok` control, and clean per-contrast `Holm(3)`.
- **Canonical Test Suite (`26/26 OK`):** adds `test_26_paper18_multilingual_in_situ_fertility_and_holm3` + `upcast_report_to_v123` (retaining `v122..v106` aliases).

---

## Quickstart (`pip`, `cargo`, `GitHub Action` & `MCP`)

```bash
pip install "omri[scan]==1.2.3"
omri --model Qwen/Qwen3-4B --dtype float16 --multilingual-mri --out mri.json
omri --mode check --after-json mri.json --policy examples/ci_policy_example.json --format sarif --out gate.sarif
cargo install omri --version "=1.2.3"
```

---

## Standalone CERN Zenodo Preprint DOIs (`#1 – #18`, `CC-BY-4.0`)

> **Publication Status Disclosure:** All eighteen papers below are **self-deposited scientific preprints** (`CC-BY-4.0` manuscripts/datasets, `Apache-2.0` software) audited by multi-model adversarial LLM Consilium rounds and reproducible binary CI gates; they have **not** undergone external academic journal or conference peer review.

| # | Code | Preprint DOI | Software Archive DOI |
| :---: | :--- | :---: | :---: |
| **18** | `OMRI-MULTILINGUAL` (`v1.2.3`) | Minting standalone preprint DOI post-release (archived in [`10.5281/zenodo.25584617`](https://doi.org/10.5281/zenodo.25584617)) | [`10.5281/zenodo.25584617`](https://doi.org/10.5281/zenodo.25584617) |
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

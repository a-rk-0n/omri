# `OMRI` (`Open LLM MRI`) v1.1.3 — Full Mechanistic LLM MRI, Forensics, Auto-Slim, Transplant, Honest Atlas, SARIF CI Gate & MCP Suite

[![CI](https://github.com/a-rk-on/omri/actions/workflows/ci.yml/badge.svg)](https://github.com/a-rk-on/omri/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/badge/PyPI-omri%3D%3D1.1.3-blue)](https://pypi.org/project/omri/1.1.3/)
[![crates.io](https://img.shields.io/badge/crates.io-omri%3D%3D1.1.3-orange)](https://crates.io/crates/omri)
[![CERN Zenodo DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25427152.svg)](https://doi.org/10.5281/zenodo.25427152)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-green.svg)](LICENSE)

> **`Мы принимаем критику · Мы любим критику · Мы растём на критике`** (`Science(Honesty) = Result`)  
> **Website:** https://a-rk-on.github.io/#section-omri · **Concept DOI (latest):** [`10.5281/zenodo.25320884`](https://doi.org/10.5281/zenodo.25320884) · **Pinned Version DOI:** [`10.5281/zenodo.25427152`](https://doi.org/10.5281/zenodo.25427152) (`v1.1.2` pinned; `v1.1.3` Zenodo DOI minting)

---

## What's New in `OMRI v1.1.3` (`44` Python Modules, Pure `NumPy` Core)

- **Blind Customs X-Ray (`--mode forensics` — `omri.instruments.forensics`):** `F1–F6` detectors (Shannon white-noise causality & future-token lookahead leak probe, cloned/hollow layers, Franken-merge seams, rank-1 edit/trojan norm spikes, `NaN/Inf/zero` tensor sanity, claimed-context vs `8-Key Passkey` audit).
- **Auto-Slim v1.1 (`--mode slim` — `omri.recipes.auto_slim`):** Stratified per-layer KV & weight compression planner with `Focused-Contest Token-Difficulty KL`, `Dense-Expert Hessian`, and `Worst-Class Exact-Byte Knapsack` (`MIT`-attributed `LookAtMyQuant` formulation), plus `llama.cpp` & `vLLM` exports.
- **Surgical Transplant Planner (`--mode transplant` — `omri.recipes.transplant`):** Vendor-neutral 3-Wave `Attention -> O(1) Matrix-Recurrent` graft blueprint with Harmonic Octave timescale banding (`tau_1 << tau_2 << tau_3`, infra-slow `w_upper_clamp = -ln(1024)`).
- **Multi-Model Honest Atlas (`--mode atlas-multi` — `omri.report.atlas_multi`):** 6-axis leaderboard (`Universal`, `Edge 8 GiB @ 32K`, `Server 80 GiB B=16 @ 128K`) with JSON, Markdown & zero-CDN offline HTML output.
- **`SARIF 2.1.0`, GFM Markdown & GitHub Action (`--format json|sarif|md`, `action.yml`):** Drop-in `uses: a-rk-on/omri@v1.1.3` CI gate uploading native `SARIF 2.1.0` alerts to GitHub Security.
- **Zero-Dependency `stdio` MCP Server (`omri --mode mcp`):** Exposes `7` OMRI tools directly to `Claude Code`, `Cursor`, `ZCode`, and `Antigravity`.
- **Forward-Compatible Cache Dispatcher (`omri.core.cache_call`):** Auto-selects `cache=` (`transformers >= 5.40`) vs `past_key_values=` (older releases / mocks).

---

## Quickstart (`pip`, `cargo`, `GitHub Action` & `MCP`)

```bash
pip install "omri[scan]==1.1.3"

# 1. Full 8-Instrument Single-Session Scan + Offline HTML5/SVG Atlas
omri --model Qwen/Qwen2.5-1.5B --dtype float16 --rate-distortion --verify-slim-recipe \
     --task-kernel --rag-kag-mri --cot-mri --agent-mri --quant-mri \
     --out mri.json --out-html atlas.html

# 2. Forensics (F1-F6), Auto-Slim v1.1, Transplant Blueprint & Multi-Model Honest Atlas
omri --mode forensics --model Qwen/Qwen2.5-1.5B --layer-json mri.json --format sarif --out forensics.sarif
omri --mode slim --layer-json mri.json --tier balanced_prod --out slim_plan.json
omri --mode transplant --layer-json mri.json --target-mode pure_o1 --out transplant.json
omri --mode atlas-multi --reports mri.json --format md --out atlas.md --out-html atlas_multi.html

# 3. Deterministic CI/CD Gate (SARIF 2.1.0 / Markdown / JSON; exit 0=PASS, 2=BLOCK)
omri --mode check --after-json mri.json --policy examples/ci_policy_example.json --format sarif --out gate.sarif

# 4. Zero-Dependency MCP Server for AI Coding Agents (`7` tools)
omri --mode mcp

# 5. Companion Zero-Dependency Rust Tensor & Byte-Ledger CLI
cargo install omri --version "=1.1.3"
```

---

## CERN Zenodo DOI Registry & Self-Deposited Scientific Preprints (`#1 – #8`)

> **Publication Status Disclosure:** All eight papers below are **self-deposited scientific preprints** (`CC-BY-4.0` manuscripts/datasets, `Apache-2.0` software) audited by multi-model adversarial LLM Consilium rounds and reproducible binary CI gates; they have **not** undergone external academic journal or conference peer review.

| Artifact | Permanent `Concept DOI` | Pinned `Version / Preprint DOI` | Canonical Repository Files |
| :--- | :---: | :---: | :--- |
| **`OMRI` Software Suite (`v1.1.3`)** | [`10.5281/zenodo.25320884`](https://doi.org/10.5281/zenodo.25320884) | [`10.5281/zenodo.25427152`](https://doi.org/10.5281/zenodo.25427152) (`v1.1.2` pinned; `v1.1.3` Zenodo DOI minting; `v1.1.2`: [`10.5281/zenodo.25427152`](https://doi.org/10.5281/zenodo.25427152); `v1.1.1`: [`10.5281/zenodo.25387173`](https://doi.org/10.5281/zenodo.25387173); `v1.1.0`: [`10.5281/zenodo.25372912`](https://doi.org/10.5281/zenodo.25372912); `v1.0.6`: [`10.5281/zenodo.25330409`](https://doi.org/10.5281/zenodo.25330409)) | `omri/` (`44` modules) · `tests/test_omri_v1_0_6.py` (`16/16 OK`) · [`notebooks/OMRI_v1_1_3_1Click_Suite_Replication.ipynb`](notebooks/OMRI_v1_1_3_1Click_Suite_Replication.ipynb) |
| **Preprint #1 (`OMRI` Layer MRI `1–5`)** | — | [`10.5281/zenodo.25321036`](https://doi.org/10.5281/zenodo.25321036) | [`docs/OMRI_Paper1_Layer_MRI.md`](docs/OMRI_Paper1_Layer_MRI.md) · [`paper/arkon_v1_0_6_universal_neural_mri.tex`](paper/arkon_v1_0_6_universal_neural_mri.tex) |
| **Preprint #2 (`OMRI-KV` Live Cache MRI)** | — | [`10.5281/zenodo.25321394`](https://doi.org/10.5281/zenodo.25321394) | [`docs/OMRI_KV_Paper2_Live_Cache_MRI.md`](docs/OMRI_KV_Paper2_Live_Cache_MRI.md) · [`paper/omri_kv_live_cache_tomography.tex`](paper/omri_kv_live_cache_tomography.tex) |
| **Preprints #3–#5 (`OMRI-TK`, `FA`, `RK`)** | — | Archived in [`10.5281/zenodo.25372912`](https://doi.org/10.5281/zenodo.25372912) | `docs/OMRI_{TK,FA,RK}_Paper*.md` · `paper/omri_{tk,fa,rk}_*.tex` |
| **Preprints #6–#8 (`OMRI-COT`, `AGENT`, `QUANT/CI`)** | — | Archived in [`10.5281/zenodo.25387173`](https://doi.org/10.5281/zenodo.25387173) | `docs/OMRI_{COT,AGENT,QUANT}_Paper*.md` · `paper/omri_{cot,agent,quant}_*.tex` |

Released `2026-12-19 UTC` by **Mike Mantush** ([ORCID `0009-0004-8539-6661`](https://orcid.org/0009-0004-8539-6661)), **Arkon Research**.

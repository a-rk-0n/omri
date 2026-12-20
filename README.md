# `OMRI` (`Open LLM MRI`) v1.1.4 — Full Mechanistic LLM MRI, `QUANT v2` Operator-Shapley & Margin Tomography, Forensics, Auto-Slim, Transplant, Honest Atlas, SARIF CI Gate & MCP Suite

[![CI](https://github.com/a-rk-on/omri/actions/workflows/ci.yml/badge.svg)](https://github.com/a-rk-on/omri/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/badge/PyPI-omri%3D%3D1.1.4-blue)](https://pypi.org/project/omri/1.1.4/)
[![crates.io](https://img.shields.io/badge/crates.io-omri%3D%3D1.1.4-orange)](https://crates.io/crates/omri)
[![CERN Zenodo DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25428441.svg)](https://doi.org/10.5281/zenodo.25428441)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-green.svg)](LICENSE)

> **`Science ≈ Result(Criticism) | Honesty, Reproducibility, Openness`**  
> **Website:** https://a-rk-on.github.io/#section-omri · **Concept DOI (latest):** [`10.5281/zenodo.25320884`](https://doi.org/10.5281/zenodo.25320884) · **Pinned Version DOI:** [`10.5281/zenodo.25428441`](https://doi.org/10.5281/zenodo.25428441) (`v1.1.3` pinned; `v1.1.4` Zenodo DOI minting)

---

## What's New in `OMRI v1.1.4` (`45` Python Modules, Pure `NumPy` Core)

- **`omri.instruments.quant_v2` (Preprint #9: `OMRI-QUANT v2`):**
  - `compute_two_player_shapley_operator_decomposition`: exact 2-player sequence-mixer vs FFN Shapley attribution (`max err = 5.551e-17` nats across `502` non-degenerate layers; `48` pure-SSM `Mamba-2` layers isolated as degenerate 1-player case).
  - `select_operator_exact_byte_budget_fp16`: deterministic greedy operator density selection strictly within the per-layer `top25` FP16 reference-count ceiling (`19/19`, `max excess = 0`; beats whole-layer `Top-25%` on **`13/15` lineages in `CE` (`-0.4329` nats, `Holm-6 p = 0.001465`)** and **`11/15` better / `4/15` tied / `0/15` worse in Top-1 accuracy (`+11.02 pp`)**; upfront Class III null vs additive `OpSolo`: `p_Holm6 = 0.456299`).
  - `compute_margin_calibration_diagnostics`: `gold - rival` logit-margin collapse, fragile `(0.0, 1.5]` flip-hazard buckets (pooled `k/N` and per-model means), `Brier`, and `10-bin ECE`.
- **Full Preprint #9 Archival Bundle (`19` models / `G = 15` lineages, `34,784` `Tesla T4` evals):** Includes typeset A4 PDF, LaTeX source, Markdown manuscript, external Consilium packet, full JSON empirical ledger, and multi-vendor Consilium reviews.
- **Full `v1.1.3` Suite Retained:** Blind Forensics `F1–F6` (`--mode forensics`), Auto-Slim v1.1 (`--mode slim`), 3-Wave `O(1)` Transplant (`--mode transplant`), 6-axis Honest Atlas (`--mode atlas-multi`), `SARIF 2.1.0` / GitHub Action (`uses: a-rk-on/omri@v1.1.4`), and zero-dependency `stdio` MCP Server (`omri --mode mcp`, `7` tools).

---

## Quickstart (`pip`, `cargo`, `GitHub Action` & `MCP`)

```bash
pip install "omri[scan]==1.1.4"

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

# 4. Zero-Dependency MCP Server for AI Coding Agents (`7` tools) & Companion Rust CLI
omri --mode mcp
cargo install omri --version "=1.1.4"
```

---

## CERN Zenodo DOI Registry & Self-Deposited Scientific Preprints (`#1 – #9`)

> **Publication Status Disclosure:** All nine papers below are **self-deposited scientific preprints** (`CC-BY-4.0` manuscripts/datasets, `Apache-2.0` software) audited by multi-model adversarial LLM Consilium rounds and reproducible binary CI gates; they have **not** undergone external academic journal or conference peer review.

| Artifact | Permanent `Concept DOI` | Pinned `Version / Preprint DOI` | Canonical Repository Files |
| :--- | :---: | :---: | :--- |
| **`OMRI` Software Suite (`v1.1.4`)** | [`10.5281/zenodo.25320884`](https://doi.org/10.5281/zenodo.25320884) | [`10.5281/zenodo.25428441`](https://doi.org/10.5281/zenodo.25428441) (`v1.1.3` pinned; `v1.1.4` Zenodo DOI minting; `v1.1.3`: [`10.5281/zenodo.25428441`](https://doi.org/10.5281/zenodo.25428441); `v1.1.2`: [`10.5281/zenodo.25427152`](https://doi.org/10.5281/zenodo.25427152); `v1.1.1`: [`10.5281/zenodo.25387173`](https://doi.org/10.5281/zenodo.25387173)) | `omri/` (`45` modules) · `tests/test_omri_v1_0_6.py` (`17/17 OK`) · [`notebooks/OMRI_v1_1_4_1Click_Suite_Replication.ipynb`](notebooks/OMRI_v1_1_4_1Click_Suite_Replication.ipynb) |
| **Preprint #9 (`OMRI-QUANT v2`, `G=15`)** | [`10.5281/zenodo.25320884`](https://doi.org/10.5281/zenodo.25320884) | Archived in [`10.5281/zenodo.25428441`](https://doi.org/10.5281/zenodo.25428441) | [`PDF`](paper/OMRI_QUANT_v2_Paper9_Operator_Shapley_Real_Kernels_and_Margins_v1_1_4.pdf) · [`Markdown`](docs/OMRI_QUANT_v2_Paper9_Operator_Shapley_Real_Kernels_and_Margin_Tomography.md) · [`LaTeX`](paper/omri_quant_v2_operator_shapley_real_kernels_and_margins.tex) · [`Empirical JSON`](benchmarks/results/omri_paper9_quant_mri_v2_empirical.json) · [`Audit Packet`](docs/33b_OMRI_Paper9_External_Consilium_Packet_RU.md) |
| **Preprint #1 (`OMRI` Layer MRI `1–5`)** | — | [`10.5281/zenodo.25321036`](https://doi.org/10.5281/zenodo.25321036) | [`docs/OMRI_Paper1_Layer_MRI.md`](docs/OMRI_Paper1_Layer_MRI.md) · [`paper/arkon_v1_0_6_universal_neural_mri.tex`](paper/arkon_v1_0_6_universal_neural_mri.tex) |
| **Preprint #2 (`OMRI-KV` Live Cache MRI)** | — | [`10.5281/zenodo.25321394`](https://doi.org/10.5281/zenodo.25321394) | [`docs/OMRI_KV_Paper2_Live_Cache_MRI.md`](docs/OMRI_KV_Paper2_Live_Cache_MRI.md) · [`paper/omri_kv_live_cache_tomography.tex`](paper/omri_kv_live_cache_tomography.tex) |
| **Preprints #3–#5 (`OMRI-TK`, `FA`, `RK`)** | — | Archived in [`10.5281/zenodo.25372912`](https://doi.org/10.5281/zenodo.25372912) | `docs/OMRI_{TK,FA,RK}_Paper*.md` · `paper/omri_{tk,fa,rk}_*.tex` |
| **Preprints #6–#8 (`OMRI-COT`, `AGENT`, `QUANT/CI`)** | — | Archived in [`10.5281/zenodo.25387173`](https://doi.org/10.5281/zenodo.25387173) | `docs/OMRI_{COT,AGENT,QUANT}_Paper*.md` · `paper/omri_{cot,agent,quant}_*.tex` |

Released `2026-12-20 UTC` by **Mike Mantush** ([ORCID `0009-0004-8539-6661`](https://orcid.org/0009-0004-8539-6661)), **Arkon Research**.

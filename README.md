# `OMRI` (`Open LLM MRI`) v1.1.6 — Full Mechanistic LLM MRI, `OMRI-ABSTENTION` Epistemic Calibration, `OMRI-MULTITURN`, `QUANT v2`, Forensics, Auto-Slim, Transplant, Honest Atlas, SARIF CI Gate & MCP Suite

[![CI](https://github.com/a-rk-on/omri/actions/workflows/ci.yml/badge.svg)](https://github.com/a-rk-on/omri/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/badge/PyPI-omri%3D%3D1.1.6-blue)](https://pypi.org/project/omri/1.1.6/)
[![crates.io](https://img.shields.io/badge/crates.io-omri%3D%3D1.1.6-orange)](https://crates.io/crates/omri)
[![CERN Zenodo DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25438902.svg)](https://doi.org/10.5281/zenodo.25438902)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-green.svg)](LICENSE)

> **`Science ≈ Result(Criticism) | Honesty, Reproducibility, Openness`**  
> **Website:** https://a-rk-on.github.io/#section-omri · **Concept DOI (latest):** [`10.5281/zenodo.25320884`](https://doi.org/10.5281/zenodo.25320884) · **Pinned Version DOI:** [`10.5281/zenodo.25438902`](https://doi.org/10.5281/zenodo.25438902) (`v1.1.5` pinned; `v1.1.6` Zenodo DOI minting)

---

## What's New in `OMRI v1.1.6` (`47` Python Modules, Pure `NumPy` Core)

- **`omri.instruments.abstention_mri` (Preprint #11: `OMRI-ABSTENTION`, `--abstention-mri`, `--abstention-jsonl`):**
  - `decompose_abstention_subspace_kl`: exact `FP64` `V_abstain ⊔ V_answer ⊔ V_other` Kullback–Cover–Thomas chain-rule partition (`max err <= 1.421e-14` nats across `21,888` `Tesla T4` evaluations).
  - Structural `Hamming == 1`, `dL == 0` item-pair interventions (zero padding tokens): `present <-> absent` query-key swap & exact token-multiset `Forward <-> Reversed` ledger permutation across `19` open-weight models / `G = 15` lineages (`FP16`, `nf4_g64` confirmatory, `w3_g64` exploratory).
  - `compute_exact_auroc` (Wilcoxon–Mann–Whitney with `0.5` ties), `compute_binary_ece_brier`, exact `k/N` counts, unrestricted full-vocab argmax tracking, `evaluate_abstention_lofo_nested_conformal` (**true nested `5-fit / 9-cal` family-held-out split-conformal calibration**), `analyze_abstention_yates_2x2x2_cohort`, and `audit_custom_abstention_jsonl`.
  - Pre-registered `FP16` competence gate (`>= 70%` ret & `>= 70%` abs): `6/19` models (`G_comp = 5`); all `19/19` retained unconditionally.
- **Fixes & Hardening:** `omri/instruments/multiturn_mri.py` docstrings aligned with `v1.1.5` Archival Methods Erratum; `omri/report/fuse.py` docstring refreshed; `upcast_report_to_v116` added.
- **Full `v1.1.5` Suite Retained:** `OMRI-MULTITURN`, `QUANT v2`, Blind Forensics `F1–F6`, Auto-Slim v1.1, 3-Wave `O(1)` Transplant, 6-axis Honest Atlas, `SARIF 2.1.0` / GitHub Action (`uses: a-rk-on/omri@v1.1.6`), and zero-dependency `stdio` MCP Server (`omri --mode mcp`, `7` tools).

---

## Quickstart (`pip`, `cargo`, `GitHub Action` & `MCP`)

```bash
pip install "omri[scan]==1.1.6"

# 1. Full 8-Instrument + OMRI-MULTITURN + OMRI-ABSTENTION Single-Session Scan + Offline HTML5/SVG Atlas
omri --model Qwen/Qwen2.5-1.5B --dtype float16 --rate-distortion --verify-slim-recipe \
     --task-kernel --rag-kag-mri --cot-mri --agent-mri --quant-mri \
     --multiturn-mri --abstention-mri --out mri.json --out-html atlas.html

# 2. Forensics (F1-F6), Auto-Slim v1.1, Transplant Blueprint & Multi-Model Honest Atlas
omri --mode forensics --model Qwen/Qwen2.5-1.5B --layer-json mri.json --format sarif --out forensics.sarif
omri --mode slim --layer-json mri.json --tier balanced_prod --out slim_plan.json
omri --mode transplant --layer-json mri.json --target-mode pure_o1 --out transplant.json
omri --mode atlas-multi --reports mri.json --format md --out atlas.md --out-html atlas_multi.html

# 3. Deterministic CI/CD Gate (SARIF 2.1.0 / Markdown / JSON; exit 0=PASS, 2=BLOCK)
omri --mode check --after-json mri.json --policy examples/ci_policy_example.json --format sarif --out gate.sarif

# 4. Zero-Dependency MCP Server (`7` tools) & Companion Rust CLI
omri --mode mcp
cargo install omri --version "=1.1.6"
```

---

## CERN Zenodo DOI Registry & Self-Deposited Scientific Preprints (`#1 – #11`)

> **Publication Status Disclosure:** All eleven papers below are **self-deposited scientific preprints** (`CC-BY-4.0` manuscripts/datasets, `Apache-2.0` software) audited by multi-model adversarial LLM Consilium rounds and reproducible binary CI gates; they have **not** undergone external academic journal or conference peer review.

| Artifact | Permanent `Concept DOI` | Pinned `Version / Preprint DOI` | Canonical Repository Files |
| :--- | :---: | :---: | :--- |
| **`OMRI` Software Suite (`v1.1.6`)** | [`10.5281/zenodo.25320884`](https://doi.org/10.5281/zenodo.25320884) | [`10.5281/zenodo.25438902`](https://doi.org/10.5281/zenodo.25438902) (`v1.1.5` pinned; `v1.1.6` Zenodo DOI minting; `v1.1.5`: [`10.5281/zenodo.25438902`](https://doi.org/10.5281/zenodo.25438902); `v1.1.4`: [`10.5281/zenodo.25433861`](https://doi.org/10.5281/zenodo.25433861)) | `omri/` (`47` modules) · `tests/test_omri_v1_0_6.py` (`19/19 OK`) · [`notebooks/OMRI_v1_1_6_1Click_Suite_Replication.ipynb`](notebooks/OMRI_v1_1_6_1Click_Suite_Replication.ipynb) |
| **Preprint #11 (`OMRI-ABSTENTION`, `G=15`)** | [`10.5281/zenodo.25320884`](https://doi.org/10.5281/zenodo.25320884) | Archived in [`10.5281/zenodo.25438902`](https://doi.org/10.5281/zenodo.25438902) | [`PDF`](paper/OMRI_ABSTENTION_Paper11_Epistemic_Self_Knowledge_and_Calibration_Tomography_v1_1_6.pdf) · [`Markdown`](docs/OMRI_ABSTENTION_Paper11_Epistemic_Self_Knowledge_and_Calibration_Tomography.md) · [`LaTeX`](paper/omri_abstention_epistemic_calibration.tex) · [`Empirical JSON`](benchmarks/results/omri_paper11_abstention_mri_empirical.json) · [`Audit Packet`](docs/35b_OMRI_Paper11_External_Consilium_Packet_RU.md) |
| **Preprint #10 (`OMRI-MULTITURN`, `G=15`)** | — | Archived in [`10.5281/zenodo.25438902`](https://doi.org/10.5281/zenodo.25438902) | `docs/OMRI_MULTITURN_Paper10_*.md` · `paper/omri_multiturn_*.tex` |
| **Preprint #9 (`OMRI-QUANT v2`, `G=15`)** | — | Archived in [`10.5281/zenodo.25433861`](https://doi.org/10.5281/zenodo.25433861) | `docs/OMRI_QUANT_v2_Paper9_*.md` · `paper/omri_quant_v2_*.tex` |
| **Preprint #1 (`OMRI` Layer MRI `1–5`)** | — | [`10.5281/zenodo.25321036`](https://doi.org/10.5281/zenodo.25321036) | [`docs/OMRI_Paper1_Layer_MRI.md`](docs/OMRI_Paper1_Layer_MRI.md) · [`paper/arkon_v1_0_6_universal_neural_mri.tex`](paper/arkon_v1_0_6_universal_neural_mri.tex) |
| **Preprint #2 (`OMRI-KV` Live Cache MRI)** | — | [`10.5281/zenodo.25321394`](https://doi.org/10.5281/zenodo.25321394) | [`docs/OMRI_KV_Paper2_Live_Cache_MRI.md`](docs/OMRI_KV_Paper2_Live_Cache_MRI.md) · [`paper/omri_kv_live_cache_tomography.tex`](paper/omri_kv_live_cache_tomography.tex) |
| **Preprints #3–#5 (`OMRI-TK`, `FA`, `RK`)** | — | Archived in [`10.5281/zenodo.25372912`](https://doi.org/10.5281/zenodo.25372912) | `docs/OMRI_{TK,FA,RK}_Paper*.md` · `paper/omri_{tk,fa,rk}_*.tex` |
| **Preprints #6–#8 (`OMRI-COT`, `AGENT`, `QUANT/CI`)** | — | Archived in [`10.5281/zenodo.25387173`](https://doi.org/10.5281/zenodo.25387173) | `docs/OMRI_{COT,AGENT,QUANT}_Paper*.md` · `paper/omri_{cot,agent,quant}_*.tex` |

Released `2026-12-21 UTC` by **Mike Mantush** ([ORCID `0009-0004-8539-6661`](https://orcid.org/0009-0004-8539-6661)), **Arkon Research**.

# `OMRI` (`Open LLM MRI`) v1.1.9 — Full Mechanistic LLM MRI, `OMRI-KVCACHE-CONFIRM-7B`, `OMRI-KVCACHE-COMPETENT-2K`, `OMRI-KVCACHE-FRACTURE`, `OMRI-ABSTENTION`, `OMRI-MULTITURN`, `QUANT v2`, Forensics, Auto-Slim, Transplant, Honest Atlas, SARIF CI Gate & MCP Suite

[![CI](https://github.com/a-rk-on/omri/actions/workflows/ci.yml/badge.svg)](https://github.com/a-rk-on/omri/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/badge/PyPI-omri%3D%3D1.1.9-blue)](https://pypi.org/project/omri/1.1.9/)
[![crates.io](https://img.shields.io/badge/crates.io-omri%3D%3D1.1.9-orange)](https://crates.io/crates/omri)
[![CERN Zenodo DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25487056.svg)](https://doi.org/10.5281/zenodo.25487056)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-green.svg)](LICENSE)

> **`Science ≈ Result(Criticism) | Honesty, Reproducibility, Openness`**  
> **Website:** https://a-rk-on.github.io/#section-omri · **Concept DOI (latest):** [`10.5281/zenodo.25320884`](https://doi.org/10.5281/zenodo.25320884) · **Pinned Version DOI:** [`10.5281/zenodo.25487056`](https://doi.org/10.5281/zenodo.25487056) (`v1.1.8` pinned; `v1.1.9` Zenodo DOI minting)

---

## What's New in `OMRI v1.1.9` (`50` Python Modules, Pure `NumPy` Core)

- **`omri.instruments.kv_confirm_7b_mri` (Preprint #14: `OMRI-KVCACHE-CONFIRM-7B`, `--kv-confirm-mri`, `--kv-confirm-jsonl`):**
  - **Layer-residency-aware analytical packed-byte budget matching** (`compute_physical_per_layer_byte_budget` + `build_model_physical_byte_plan`: BF16 fake-QDQ vs live evicted BF16 cache using each layer's live cached length `L_live(l)` — e.g. `1023 = SWA - 1` on sliding layers vs `1536` on full layers), eliminating the `1.82x`/`2.14x` analytical headroom confound from Preprint #13.
  - **Multi-GPU device-safe QDQ** (`apply_single_axis_kv_qdq_device_safe`) asserting strict per-layer device and dtype invariance under `device_map="auto"` (`2x Tesla T4 30 GiB`).
  - **Template B chronological `SET -> UPDATE -> CURRENT` overwrite** (`build_kv_chronological_update_items`, `dL == 0`, exact `Counter` multiset equality, balanced `Hamming == 2` positional swap) alongside byte-identical Template A (`Hamming == 1`).
  - **Confirmatory `Holm(3)` log-ratio suite** (`analyze_kv_confirm_7b_holm3`): `19` `2.57B–8.83B` / hybrid / `0-KV` models (`G = 17` lineages, `87,347` deterministic `2x T4` forward calls, `chain_err <= 1.421e-14` nats, `8/12` primary `G_kv` lineages passing pooled `>= 90/128` competence gate), exact `2^G` sign-flip, exact Wilcoxon signed-rank, `10,000`-resample BCa `95%` CI, and dual-criterion intersection-union `TOST`.
- **Canonical Test Suite (`22/22 OK`):** adds `test_22_paper14_kv_confirm_7b_physical_swa_and_holm3` + `upcast_report_to_v119` (retaining `v118..v106/v120` aliases).

---

## Quickstart (`pip`, `cargo`, `GitHub Action` & `MCP`)

```bash
pip install "omri[scan]==1.1.9"
omri --model Qwen/Qwen2.5-7B-Instruct --dtype bfloat16 --kv-confirm-mri --out mri.json
omri --mode check --after-json mri.json --policy examples/ci_policy_example.json --format sarif --out gate.sarif
cargo install omri --version "=1.1.9"
```

---

## CERN Zenodo DOI Registry & Self-Deposited Scientific Preprints (`#1 – #14`)

> **Publication Status Disclosure:** All fourteen papers below are **self-deposited scientific preprints** (`CC-BY-4.0` manuscripts/datasets, `Apache-2.0` software) audited by multi-model adversarial LLM Consilium rounds and reproducible binary CI gates; they have **not** undergone external academic journal or conference peer review.

| Artifact | Permanent `Concept DOI` | Pinned `Version / Preprint DOI` | Canonical Repository Files |
| :--- | :---: | :---: | :--- |
| **`OMRI` Software Suite (`v1.1.9`)** | [`10.5281/zenodo.25320884`](https://doi.org/10.5281/zenodo.25320884) | [`10.5281/zenodo.25487056`](https://doi.org/10.5281/zenodo.25487056) (`v1.1.8` pinned; `v1.1.9` Zenodo DOI minting; `v1.1.8`: [`10.5281/zenodo.25487056`](https://doi.org/10.5281/zenodo.25487056)) | `omri/` (`50` modules) · `tests/test_omri_suite.py` (`22/22 OK`) · [`notebooks/OMRI_v1_1_9_1Click_Suite_Replication.ipynb`](notebooks/OMRI_v1_1_9_1Click_Suite_Replication.ipynb) |
| **Preprint #14 (`OMRI-KVCACHE-CONFIRM-7B`, `G=17`)** | [`10.5281/zenodo.25320884`](https://doi.org/10.5281/zenodo.25320884) | Archived in [`10.5281/zenodo.25487056`](https://doi.org/10.5281/zenodo.25487056) | [`PDF`](paper/OMRI_KVCACHE_CONFIRM_7B_Paper14_Confirmatory_Single_Axis_KV_and_Physical_SWA_Eviction_v1_1_9.pdf) · [`Markdown`](docs/OMRI_KVCACHE_CONFIRM_7B_Paper14_Confirmatory_Single_Axis_KV_and_Physical_SWA_Eviction.md) · [`LaTeX`](paper/omri_kvcache_confirm_7b_physical_swa_and_template_b.tex) · [`Empirical JSON`](benchmarks/results/omri_paper14_kv_confirm_7b_empirical.json) · [`Prespec`](benchmarks/results/omri_paper14_prespec.json) · [`Audit Packet`](docs/38b_OMRI_Paper14_External_Consilium_Packet_RU.md) |
| **Preprint #13 (`OMRI-KVCACHE-COMPETENT-2K`, `G=15`)** | — | Archived in [`10.5281/zenodo.25487056`](https://doi.org/10.5281/zenodo.25487056) | `docs/OMRI_KVCACHE_COMPETENT_2K_Paper13_*.md` |
| **Preprints #9–#12 (`QUANT v2`, `MULTITURN`, `ABSTENTION`, `KVCACHE-FRACTURE`)** | — | [`10.5281/zenodo.25433861`](https://doi.org/10.5281/zenodo.25433861) .. [`10.5281/zenodo.25478027`](https://doi.org/10.5281/zenodo.25478027) | `docs/OMRI_*_Paper*.md` |
| **Preprints #1–#8 (`Layer/KV`, `TK/FA/RK`, `COT/AGENT/QUANT`)** | — | [`10.5281/zenodo.25321036`](https://doi.org/10.5281/zenodo.25321036), [`10.5281/zenodo.25321394`](https://doi.org/10.5281/zenodo.25321394), [`10.5281/zenodo.25372912`](https://doi.org/10.5281/zenodo.25372912), [`10.5281/zenodo.25387173`](https://doi.org/10.5281/zenodo.25387173) | `docs/OMRI_*_Paper*.md` |

Released `2026-12-22 UTC` by **Mike Mantush** ([ORCID `0009-0004-8539-6661`](https://orcid.org/0009-0004-8539-6661)), **Arkon Research**.

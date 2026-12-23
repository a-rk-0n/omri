# `OMRI` (`Open LLM MRI`) v1.2.0 — Full Mechanistic LLM MRI, `OMRI-EVICT-RETENTION-LOG`, `KVCACHE-CONFIRM-7B`, `KVCACHE-COMPETENT-2K`, `KVCACHE-FRACTURE`, `ABSTENTION`, `MULTITURN`, `QUANT v2`, Forensics, Auto-Slim, Transplant, Honest Atlas, SARIF CI Gate & MCP Suite

[![CI](https://github.com/a-rk-on/omri/actions/workflows/ci.yml/badge.svg)](https://github.com/a-rk-on/omri/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/badge/PyPI-omri%3D%3D1.2.0-blue)](https://pypi.org/project/omri/1.2.0/)
[![crates.io](https://img.shields.io/badge/crates.io-omri%3D%3D1.2.0-orange)](https://crates.io/crates/omri)
[![CERN Zenodo DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25509404.svg)](https://doi.org/10.5281/zenodo.25509404)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-green.svg)](LICENSE)

> **`Science ≈ Result(Criticism) | Honesty, Reproducibility, Openness`**  
> **Website:** https://a-rk-on.github.io/#section-omri · **Concept DOI (latest):** [`10.5281/zenodo.25320884`](https://doi.org/10.5281/zenodo.25320884) · **Pinned Version DOI:** [`10.5281/zenodo.25509404`](https://doi.org/10.5281/zenodo.25509404) (`v1.1.9` pinned; `v1.2.0` Zenodo DOI minting)

---

## What's New in `OMRI v1.2.0` (`51` Python Modules, Pure `NumPy` Core)

- **`omri.instruments.evict_retention_mri` (Preprint #15: `OMRI-EVICT-RETENTION-LOG`, `--evict-retention-mri`, `--evict-retention-jsonl`):**
  - **`Q`-blocked exact `FP32` attention scorer** (`compute_qblocked_h2o_and_snapkv_scores`, zero `[H_q, T, T]` materialization, logit softcap + SWA mask, verified `100.0%` top-k parity vs dense single-block reference).
  - **Provenance-tracked per-layer fact/value-token retention telemetry** (`compute_eviction_keep_with_provenance`, `compute_fact_retention_telemetry`: exact conservation `sink + recent + attn_selected + outside_swa + evicted == total` across `450` cells).
  - **Fixed-`T` causal policy-buffer cliff & clean `Holm(2)` analyzer** (`build_retention_cliff_offset_items`, `analyze_evict_retention_holm2`: `H1` `H2O-75%` vs `H2O-50%` `DiD` at `T=1536, keep=502`; `H2` OLS slope of `log((KL_Q10+eps)/(KL_Q00+eps))` vs `log2(T/512)` on `{512, 1536, 4096}` across `7` competent disjoint lineages under unified `transformers 5.20.2`, `Bonferroni(2)` alongside, **zero** manipulation checks inside Holm).
- **`transformers 5.x` `"linear_attention"` Fix (`omri/core/cache_adapter.py`):** excludes `"linear"` from `infer_configured_attention_layer_indices`, natively returning `[]` on `mamba2-2.7b-hf` (`layer_types=["linear_attention"]*64`).
- **Canonical Test Suite (`23/23 OK`):** adds `test_23_paper15_evict_retention_qblock_and_linear_fix` + `upcast_report_to_v120` (retaining `v119..v106` aliases).

---

## Quickstart (`pip`, `cargo`, `GitHub Action` & `MCP`)

```bash
pip install "omri[scan]==1.2.0"
omri --model Qwen/Qwen2.5-7B-Instruct --dtype bfloat16 --evict-retention-mri --out mri.json
omri --mode check --after-json mri.json --policy examples/ci_policy_example.json --format sarif --out gate.sarif
cargo install omri --version "=1.2.0"
```

---

## CERN Zenodo DOI Registry & Self-Deposited Scientific Preprints (`#1 – #15`)

> **Publication Status Disclosure:** All fifteen papers below are **self-deposited scientific preprints** (`CC-BY-4.0` manuscripts/datasets, `Apache-2.0` software) audited by multi-model adversarial LLM Consilium rounds and reproducible binary CI gates; they have **not** undergone external academic journal or conference peer review.

| Artifact | Permanent `Concept DOI` | Pinned `Version / Preprint DOI` | Canonical Repository Files |
| :--- | :---: | :---: | :--- |
| **`OMRI` Software Suite (`v1.2.0`)** | [`10.5281/zenodo.25320884`](https://doi.org/10.5281/zenodo.25320884) | [`10.5281/zenodo.25509404`](https://doi.org/10.5281/zenodo.25509404) (`v1.1.9` pinned; `v1.2.0` Zenodo DOI minting; `v1.1.9`: [`10.5281/zenodo.25509404`](https://doi.org/10.5281/zenodo.25509404)) | `omri/` (`51` modules) · `tests/test_omri_suite.py` (`23/23 OK`) · [`notebooks/OMRI_v1_2_0_1Click_Suite_Replication.ipynb`](notebooks/OMRI_v1_2_0_1Click_Suite_Replication.ipynb) |
| **Preprint #15 (`OMRI-EVICT-RETENTION-LOG`, `17` lineages)** | [`10.5281/zenodo.25320884`](https://doi.org/10.5281/zenodo.25320884) | Archived in [`10.5281/zenodo.25509404`](https://doi.org/10.5281/zenodo.25509404) | [`PDF`](paper/OMRI_EVICT_RETENTION_LOG_Paper15_Causal_Buffer_Cliff_and_Long_Context_KV_Scaling_v1_2_0.pdf) · [`Markdown`](docs/OMRI_EVICT_RETENTION_LOG_Paper15_Causal_Buffer_Cliff_and_Long_Context_KV_Scaling.md) · [`LaTeX`](paper/omri_evict_retention_log_and_long_ctx.tex) · [`Empirical JSON`](benchmarks/results/omri_paper15_evict_retention_empirical.json) · [`Prespec`](benchmarks/results/omri_paper15_prespec.json) · [`Audit Packet`](docs/39b_OMRI_Paper15_External_Consilium_Packet_RU.md) |
| **Preprint #14 (`OMRI-KVCACHE-CONFIRM-7B`, `G=17`)** | — | Archived in [`10.5281/zenodo.25509404`](https://doi.org/10.5281/zenodo.25509404) | `docs/OMRI_KVCACHE_CONFIRM_7B_Paper14_*.md` |
| **Preprint #13 (`OMRI-KVCACHE-COMPETENT-2K`, `G=15`)** | — | Archived in [`10.5281/zenodo.25487056`](https://doi.org/10.5281/zenodo.25487056) | `docs/OMRI_KVCACHE_COMPETENT_2K_Paper13_*.md` |
| **Preprints #9–#12 (`QUANT v2`, `MULTITURN`, `ABSTENTION`, `KVCACHE-FRACTURE`)** | — | [`10.5281/zenodo.25433861`](https://doi.org/10.5281/zenodo.25433861) .. [`10.5281/zenodo.25478027`](https://doi.org/10.5281/zenodo.25478027) | `docs/OMRI_*_Paper*.md` |
| **Preprints #1–#8 (`Layer/KV`, `TK/FA/RK`, `COT/AGENT/QUANT`)** | — | [`10.5281/zenodo.25321036`](https://doi.org/10.5281/zenodo.25321036), [`10.5281/zenodo.25321394`](https://doi.org/10.5281/zenodo.25321394), [`10.5281/zenodo.25372912`](https://doi.org/10.5281/zenodo.25372912), [`10.5281/zenodo.25387173`](https://doi.org/10.5281/zenodo.25387173) | `docs/OMRI_*_Paper*.md` |

Released `2026-12-23 UTC` by **Mike Mantush** ([ORCID `0009-0004-8539-6661`](https://orcid.org/0009-0004-8539-6661)), **Arkon Research**.

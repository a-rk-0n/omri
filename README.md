# `OMRI` (`Open LLM MRI`) v1.2.1 — Full Mechanistic LLM MRI, `OMRI-KVCACHE-PACKED-INT4`, `EVICT-RETENTION-LOG`, `KVCACHE-CONFIRM-7B`, `KVCACHE-COMPETENT-2K`, `KVCACHE-FRACTURE`, `ABSTENTION`, `MULTITURN`, `QUANT v2`, Forensics, Auto-Slim, Transplant, Honest Atlas, SARIF CI Gate & MCP Suite

[![CI](https://github.com/a-rk-on/omri/actions/workflows/ci.yml/badge.svg)](https://github.com/a-rk-on/omri/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/badge/PyPI-omri%3D%3D1.2.1-blue)](https://pypi.org/project/omri/1.2.1/)
[![crates.io](https://img.shields.io/badge/crates.io-omri%3D%3D1.2.1-orange)](https://crates.io/crates/omri)
[![CERN Zenodo DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25550992.svg)](https://doi.org/10.5281/zenodo.25550992)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-green.svg)](LICENSE)

> **`Science ≈ Result(Criticism) | Honesty, Reproducibility, Openness`**  
> **Website:** https://a-rk-on.github.io/#section-omri · **Concept DOI (latest):** [`10.5281/zenodo.25320884`](https://doi.org/10.5281/zenodo.25320884) · **Pinned Version DOI:** [`10.5281/zenodo.25550992`](https://doi.org/10.5281/zenodo.25550992) (`v1.2.0` pinned; `v1.2.1` Zenodo DOI minting)

---

## What's New in `OMRI v1.2.1` (`52` Python Modules, Pure `NumPy` Core)

- **`omri.instruments.kv_packed_int4_mri` (Preprint #16: `OMRI-KVCACHE-PACKED-INT4`):**
  - **Real bit-packed `uint8` (`2 × 4-bit` nibbles/byte) `INT4` KV-cache engine** (`PackedInt4LayerState`, `pack_tensor_int4_uint8`, `unpack_tensor_int4_eager`, lazy `@triton.jit` fused `unpack_tensor_int4_triton`, `fake_qdq_from_pack_params`, rolling unquantized residual tail `r_keep`).
  - **Exact physical GPU storage & allocator accounting** (`deduplicated_storage_nbytes` via `untyped_storage().data_ptr()`, `compute_packed_int4_analytical_bytes` supporting non-divisible `head_dim=80`, verified `65/65` cells exact byte match).
  - **Native `Tesla T4 (sm_75) FP16 + SDPA` systems & quality benchmark (`17` models: `G_elig=13` primary + `3` SWA + `1` zero-KV):** clean non-tautological **`Holm(3)`** (`Bonferroni(3)` alongside, exact `2^G` sign-flip, `10k BCa` sorted by `family_id`, `G < 8` auto-downgrade).
- **Canonical Test Suite (`24/24 OK`):** adds `test_24_paper16_packed_int4_bit_exact_and_holm3` + `upcast_report_to_v121` (retaining `v120..v106` aliases).

---

## Quickstart (`pip`, `cargo`, `GitHub Action` & `MCP`)

```bash
pip install "omri[scan]==1.2.1"
omri --model Qwen/Qwen2.5-7B-Instruct --dtype float16 --evict-retention-mri --out mri.json
omri --mode check --after-json mri.json --policy examples/ci_policy_example.json --format sarif --out gate.sarif
cargo install omri --version "=1.2.1"
```

---

## CERN Zenodo DOI Registry & Self-Deposited Scientific Preprints (`#1 – #16`)

> **Publication Status Disclosure:** All sixteen papers below are **self-deposited scientific preprints** (`CC-BY-4.0` manuscripts/datasets, `Apache-2.0` software) audited by multi-model adversarial LLM Consilium rounds and reproducible binary CI gates; they have **not** undergone external academic journal or conference peer review.

| Artifact | Permanent `Concept DOI` | Pinned `Version / Preprint DOI` | Canonical Repository Files |
| :--- | :---: | :---: | :--- |
| **`OMRI` Software Suite (`v1.2.1`)** | [`10.5281/zenodo.25320884`](https://doi.org/10.5281/zenodo.25320884) | [`10.5281/zenodo.25550992`](https://doi.org/10.5281/zenodo.25550992) (`v1.2.0` pinned; `v1.2.1` Zenodo DOI minting; `v1.2.0`: [`10.5281/zenodo.25550992`](https://doi.org/10.5281/zenodo.25550992)) | `omri/` (`52` modules) · `tests/test_omri_suite.py` (`24/24 OK`) · [`notebooks/OMRI_v1_2_1_1Click_Suite_Replication.ipynb`](notebooks/OMRI_v1_2_1_1Click_Suite_Replication.ipynb) |
| **Preprint #16 (`OMRI-KVCACHE-PACKED-INT4`, `17` models)** | [`10.5281/zenodo.25320884`](https://doi.org/10.5281/zenodo.25320884) | Archived in [`10.5281/zenodo.25550992`](https://doi.org/10.5281/zenodo.25550992) | [`PDF`](paper/OMRI_KVCACHE_PACKED_INT4_Paper16_Real_BitPacked_Triton_INT4_and_Matched_Byte_Eviction_v1_2_1.pdf) · [`Markdown`](docs/OMRI_KVCACHE_PACKED_INT4_Paper16_Real_BitPacked_Triton_INT4_and_Matched_Byte_Eviction.md) · [`LaTeX`](paper/omri_kvcache_packed_int4.tex) · [`Empirical JSON`](benchmarks/results/omri_paper16_packed_int4_empirical.json) · [`Prespec`](benchmarks/results/omri_paper16_prespec.json) · [`Audit Packet`](docs/40b_OMRI_Paper16_External_Consilium_Packet_RU.md) |
| **Preprint #15 (`OMRI-EVICT-RETENTION-LOG`, `17` lineages)** | — | Archived in [`10.5281/zenodo.25550992`](https://doi.org/10.5281/zenodo.25550992) | `docs/OMRI_EVICT_RETENTION_LOG_Paper15_*.md` |
| **Preprint #14 (`OMRI-KVCACHE-CONFIRM-7B`, `G=17`)** | — | Archived in [`10.5281/zenodo.25509404`](https://doi.org/10.5281/zenodo.25509404) | `docs/OMRI_KVCACHE_CONFIRM_7B_Paper14_*.md` |
| **Preprints #9–#13 (`QUANT v2` .. `KVCACHE-COMPETENT-2K`)** | — | [`10.5281/zenodo.25433861`](https://doi.org/10.5281/zenodo.25433861) .. [`10.5281/zenodo.25487056`](https://doi.org/10.5281/zenodo.25487056) | `docs/OMRI_*_Paper*.md` |
| **Preprints #1–#8 (`Layer/KV`, `TK/FA/RK`, `COT/AGENT/QUANT`)** | — | [`10.5281/zenodo.25321036`](https://doi.org/10.5281/zenodo.25321036), [`10.5281/zenodo.25321394`](https://doi.org/10.5281/zenodo.25321394), [`10.5281/zenodo.25372912`](https://doi.org/10.5281/zenodo.25372912), [`10.5281/zenodo.25387173`](https://doi.org/10.5281/zenodo.25387173) | `docs/OMRI_*_Paper*.md` |

Released `2026-12-23 UTC` by **Mike Mantush** ([ORCID `0009-0004-8539-6661`](https://orcid.org/0009-0004-8539-6661)), **Arkon Research**.

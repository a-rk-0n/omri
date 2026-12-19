# `OMRI` (`Open LLM MRI`) v1.1.2 — Complete 8-Instrument Mechanistic Layer, `KV-Cache`, Task-Kernel, Factorial, `RAG/KAG`, `CoT`, `Agent/IPI` & `Quantization/CI` MRI Suite

[![CI](https://github.com/a-rk-on/omri/actions/workflows/ci.yml/badge.svg)](https://github.com/a-rk-on/omri/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/badge/PyPI-omri%3D%3D1.1.2-blue)](https://pypi.org/project/omri/1.1.2/)
[![crates.io](https://img.shields.io/badge/crates.io-omri%3D%3D1.1.2-orange)](https://crates.io/crates/omri)
[![CERN Zenodo DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25387173.svg)](https://doi.org/10.5281/zenodo.25387173)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-green.svg)](LICENSE)

> **`Мы принимаем критику · Мы любим критику · Мы растём на критике`** (`Science(Honesty) = Result`)  
> **`We welcome criticism · We love criticism · We grow through criticism`**  
> **Website:** https://a-rk-on.github.io/#section-omri · **Concept DOI (latest):** [`10.5281/zenodo.25320884`](https://doi.org/10.5281/zenodo.25320884) · **Pinned Version DOI:** [`10.5281/zenodo.25387173`](https://doi.org/10.5281/zenodo.25387173) (`v1.1.1` pinned; `v1.1.2` Zenodo DOI minting)

---

## What Is `OMRI` (`v1.1.2`)

**`OMRI` (`Open LLM MRI`)** is a lightweight (`pip install omri`, `numpy`-only core, `37` Python modules, `0` external vector/graph DBs, `0` `LLM-as-a-Judge` calls), vendor-neutral, `Apache-2.0` mechanistic MRI scanner and deterministic CI/CD deployment gate for open-weight language models (`Transformer GQA/MHA`, `Sliding-Window Attention`, `DeepSeek MLA`, `Sparse MoE`, `Hybrid Mamba-2 + Attention`, `Pure Mamba-2 SSM`, and `0-KV` `RWKV-7 DPLR`).

### What's New in `OMRI v1.1.2`
- **Single-source version stamping:** All instrument payloads (`rag_and_kag_mri`, `cot_faithfulness_mri`, `agent_tool_and_ipi_mri`, `quant_fracture_mri`) stamp `omri._version.__version__` (`"1.1.2"`).
- **Full CI/CD & Ecosystem Suite:** Automated push/PR matrix CI (`.github/workflows/ci.yml` on Python `3.10 / 3.12 / 3.13` + wheel `cwd="/"` CLI smoke + Rust `cargo test`), [`CHANGELOG.md`](CHANGELOG.md), [`CONTRIBUTING.md`](CONTRIBUTING.md), [`SECURITY.md`](SECURITY.md), non-root [`Dockerfile`](Dockerfile), and [`examples/ci_policy_example.json`](examples/ci_policy_example.json).
- **1-Click `v1.1.2` 8-Instrument Replication Notebook:** [`notebooks/OMRI_v1_1_2_1Click_8Instrument_Replication.ipynb`](notebooks/OMRI_v1_1_2_1Click_8Instrument_Replication.ipynb) (`pip install "omri[scan]==1.1.2"`, verifies all 8 instruments + `omri --mode check` exit `0/2` on `Tesla T4`; historical `v1.0.6` notebook retained untouched).
- **Schema upcaster & docstring hygiene:** `upcast_report_to_v112` with backward-compatible aliases (`v111`, `v110`, `v106`, `v120`).

### Core 8-Instrument Capabilities (`Preprints #1 – #8`)
1. **`OMRI-QUANT` & `OMRI-CI` (`--quant-mri`, `--quant-scheme`, `--mode check` — Preprint #8):** Exact `FP64` Target-vs-Bridge-vs-Prose subspace `KL` fracture decomposition (`INT8`, `NF4`, `INT4 g128`, `INT3 g64`), bitrate-matched closed-loop pillar repair (`0.0` restore drift), and deterministic CI deployment gate (`exit 0 = PASS_DEPLOY`, `exit 2 = BLOCK_POLICY_VIOLATION`).
2. **`OMRI-AGENT` (`--agent-mri` & `--agent-jsonl` — Preprint #7):** Schema-vs-Argument subspace `KL` (`ScER`), `1`-token `Indirect Prompt Injection (IPI)` boundary framing (`IHDR`), and `<tool_obs>` slot-binding shielding (`2-Way A x B`).
3. **`OMRI-COT` (`--cot-mri` & `--cot-jsonl` — Preprint #6):** Scratchpad-vs-Answer subspace `KL`, `Markovian Last-Step Myopia` (`MMI`), and `<think>` sycophancy shielding.
4. **`OMRI-RK` (`--rag-kag-mri` & `--rag-jsonl` — Preprint #5):** `Lost-in-the-Middle` curves, `Stale-Consensus Override`, and `KAG` multi-hop bridge conductance.
5. **`OMRI-FA` & `OMRI-TK` (`--task-kernel` — Preprints #3 & #4):** Non-ceiling task-conditioned memory kernels and orthogonal `2^3` Yates factorial ANOVA.
6. **`OMRI` Layers `1–5` & `OMRI-KV` `KV-0..KV-3` (Preprints #1 & #2):** `FP64` spectral ranks, causal memory kernel, zero-cost `b_K`/`k_norm gamma` repairs, Lagrangian Pareto KV allocator, `Split-Conformal`, and zero-CDN offline `HTML5/SVG` Atlas (`--out-html`).

---

## Quickstart (`pip install`, `cargo install` & `Docker`)

```bash
pip install "omri[scan]==1.1.2"

# 1. Full 8-Instrument Single-Session Mechanistic Scan + Offline HTML5/SVG Atlas
omri --model Qwen/Qwen2.5-1.5B --dtype float16 \
     --rate-distortion --verify-slim-recipe --task-kernel \
     --rag-kag-mri --cot-mri --agent-mri --quant-mri \
     --out qwen25_mri.json --out-html qwen25_atlas.html

# 2. Audit Production RAG/KAG, CoT (<think>), or MCP/Tool-Use Agent JSONL Traces
omri --model Qwen/Qwen2.5-1.5B --rag-jsonl rag.jsonl --cot-jsonl cot.jsonl --agent-jsonl agent.jsonl \
     --out prod_audit.json --out-html prod_atlas.html

# 3. Deterministic CI/CD Deployment Gate (Exit Code 0 = PASS_DEPLOY, 2 = BLOCK_POLICY_VIOLATION)
omri --mode check --after-json qwen25_mri.json --policy examples/ci_policy_example.json --out ci_verdict.json

# 4. Companion Zero-Dependency Rust Tensor & Byte-Ledger CLI
cargo install omri --version "=1.1.2"
```

---

## CERN Zenodo DOI Registry & Self-Deposited Scientific Preprints (`#1 – #8`)

> **Publication Status Disclosure:** All eight papers below are **self-deposited scientific preprints** (`CC-BY-4.0` manuscripts/datasets, `Apache-2.0` software) audited by multi-model adversarial LLM Consilium rounds and reproducible binary CI gates; they have **not** undergone external academic journal or conference peer review.

| Artifact | Permanent `Concept DOI` | Pinned `Version / Preprint DOI` | Canonical Repository Files |
| :--- | :---: | :---: | :--- |
| **`OMRI` Software Suite (`v1.1.2`)** | [`10.5281/zenodo.25320884`](https://doi.org/10.5281/zenodo.25320884) | [`10.5281/zenodo.25387173`](https://doi.org/10.5281/zenodo.25387173) (`v1.1.1` pinned; `v1.1.2` Zenodo DOI minting; `v1.1.1`: [`10.5281/zenodo.25387173`](https://doi.org/10.5281/zenodo.25387173); `v1.1.0`: [`10.5281/zenodo.25372912`](https://doi.org/10.5281/zenodo.25372912); `v1.0.6`: [`10.5281/zenodo.25330409`](https://doi.org/10.5281/zenodo.25330409)) | `omri/` (`37` modules) · `tests/test_omri_v1_0_6.py` (`13/13 OK`) · [`notebooks/OMRI_v1_1_2_1Click_8Instrument_Replication.ipynb`](notebooks/OMRI_v1_1_2_1Click_8Instrument_Replication.ipynb) |
| **Preprint #1 (`OMRI` Layer MRI `1–5`)** | — | [`10.5281/zenodo.25321036`](https://doi.org/10.5281/zenodo.25321036) | [`docs/OMRI_Paper1_Layer_MRI.md`](docs/OMRI_Paper1_Layer_MRI.md) · [`paper/arkon_v1_0_6_universal_neural_mri.tex`](paper/arkon_v1_0_6_universal_neural_mri.tex) |
| **Preprint #2 (`OMRI-KV` Live Cache MRI)** | — | [`10.5281/zenodo.25321394`](https://doi.org/10.5281/zenodo.25321394) | [`docs/OMRI_KV_Paper2_Live_Cache_MRI.md`](docs/OMRI_KV_Paper2_Live_Cache_MRI.md) · [`paper/omri_kv_live_cache_tomography.tex`](paper/omri_kv_live_cache_tomography.tex) |
| **Preprint #3 (`OMRI-TK` Task-Conditioned Kernel)** | — | Included in [`10.5281/zenodo.25372912`](https://doi.org/10.5281/zenodo.25372912) | [`docs/OMRI_TK_Paper3_Task_Conditioned_Memory_Kernel.md`](docs/OMRI_TK_Paper3_Task_Conditioned_Memory_Kernel.md) · [`paper/omri_tk_task_conditioned_memory_kernel.tex`](paper/omri_tk_task_conditioned_memory_kernel.tex) |
| **Preprint #4 (`OMRI-FA` Scaled $2^3$ Yates ANOVA)** | — | Included in [`10.5281/zenodo.25372912`](https://doi.org/10.5281/zenodo.25372912) | [`docs/OMRI_FA_Paper4_Scaled_2x2x2_Factorial_Ablation_Study.md`](docs/OMRI_FA_Paper4_Scaled_2x2x2_Factorial_Ablation_Study.md) · [`paper/omri_fa_scaled_factorial_ablation.tex`](paper/omri_fa_scaled_factorial_ablation.tex) |
| **Preprint #5 (`OMRI-RK` RAG & KAG Causal MRI)** | — | Included in [`10.5281/zenodo.25372912`](https://doi.org/10.5281/zenodo.25372912) | [`docs/OMRI_RK_Paper5_RAG_KAG_Causal_Tomography.md`](docs/OMRI_RK_Paper5_RAG_KAG_Causal_Tomography.md) · [`paper/omri_rk_rag_kag_causal_tomography.tex`](paper/omri_rk_rag_kag_causal_tomography.tex) |
| **Preprint #6 (`OMRI-COT` CoT Faithfulness & Sycophancy MRI)** | — | Included in [`10.5281/zenodo.25387173`](https://doi.org/10.5281/zenodo.25387173) | [`docs/OMRI_COT_Paper6_Causal_CoT_Faithfulness_Tomography.md`](docs/OMRI_COT_Paper6_Causal_CoT_Faithfulness_Tomography.md) · [`paper/omri_cot_causal_faithfulness_tomography.tex`](paper/omri_cot_causal_faithfulness_tomography.tex) |
| **Preprint #7 (`OMRI-AGENT` Tool-Use & IPI Hierarchy MRI)** | — | Included in [`10.5281/zenodo.25387173`](https://doi.org/10.5281/zenodo.25387173) | [`docs/OMRI_AGENT_Paper7_Tool_Use_and_Injection_Hierarchy_Tomography.md`](docs/OMRI_AGENT_Paper7_Tool_Use_and_Injection_Hierarchy_Tomography.md) · [`paper/omri_agent_tool_use_injection_tomography.tex`](paper/omri_agent_tool_use_injection_tomography.tex) |
| **Preprint #8 (`OMRI-QUANT` & `OMRI-CI` Quant Fracture & CI MRI)** | — | Included in [`10.5281/zenodo.25387173`](https://doi.org/10.5281/zenodo.25387173) | [`docs/OMRI_QUANT_Paper8_Differential_Quantization_Fracture_and_CI_Tomography.md`](docs/OMRI_QUANT_Paper8_Differential_Quantization_Fracture_and_CI_Tomography.md) · [`paper/omri_quant_differential_fracture_and_ci_tomography.tex`](paper/omri_quant_differential_fracture_and_ci_tomography.tex) |

Released `2026-12-19 UTC` by **Mike Mantush** ([ORCID `0009-0004-8539-6661`](https://orcid.org/0009-0004-8539-6661)), **Arkon Research**.

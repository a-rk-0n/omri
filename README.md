# `OMRI` (`Open LLM MRI`) v1.1.7 — Full Mechanistic LLM MRI, `OMRI-KVCACHE-FRACTURE`, `OMRI-ABSTENTION`, `OMRI-MULTITURN`, `QUANT v2`, Forensics, Auto-Slim, Transplant, Honest Atlas, SARIF CI Gate & MCP Suite

[![CI](https://github.com/a-rk-on/omri/actions/workflows/ci.yml/badge.svg)](https://github.com/a-rk-on/omri/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/badge/PyPI-omri%3D%3D1.1.7-blue)](https://pypi.org/project/omri/1.1.7/)
[![crates.io](https://img.shields.io/badge/crates.io-omri%3D%3D1.1.7-orange)](https://crates.io/crates/omri)
[![CERN Zenodo DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25473508.svg)](https://doi.org/10.5281/zenodo.25473508)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-green.svg)](LICENSE)

> **`Science ≈ Result(Criticism) | Honesty, Reproducibility, Openness`**  
> **Website:** https://a-rk-on.github.io/#section-omri · **Concept DOI (latest):** [`10.5281/zenodo.25320884`](https://doi.org/10.5281/zenodo.25320884) · **Pinned Version DOI:** [`10.5281/zenodo.25473508`](https://doi.org/10.5281/zenodo.25473508) (`v1.1.6` pinned; `v1.1.7` Zenodo DOI minting)

---

## What's New in `OMRI v1.1.7` (`48` Python Modules, Pure `NumPy` Core)

- **`omri.instruments.kv_fracture_mri` (Preprint #12: `OMRI-KVCACHE-FRACTURE`, `--kv-fracture-mri`, `--kv-fracture-jsonl`):**
  - `decompose_kv_fracture_subspace_kl`: exact `FP64` `V_updated ⊔ V_stale ⊔ V_other` Kullback–Cover–Thomas chain-rule partition (`max err <= 7.105e-15` nats across `24,332` deterministic `Tesla T4` evaluations).
  - `compute_kivi_quantized_prefix_len` & `verify_kivi_fact_flush_invariant`: enforces complete `KIVI (g=32, r=32)` flush into the quantized block (`>=39`-token safety margin, `100%` sliding-window residency incl. `gemma-3-1b-pt`† `FP32`, `0.0` KV no-op drift on `G_0kv=2`).
  - Symmetric 2-record `Hamming == 1`, `dL == 0` selector pairs sharing quantized prefix caches (`1,216/1,216` pairs audited across all `19` real tokenizers), `apply_kivi_or_wrong_axis_to_tensors` (`INT8/INT4/INT2` + wrong-axis `INT4`), exact `2^G` sign-flip & Student-`t` Yates ANOVA, nested family-held-out split-conformal calibration (`is_vacuous_infinite_bound` flag), and `audit_custom_kv_fracture_jsonl`.
  - Confirmatory `Holm(6)` (1-sided positive): **`0/6` rejected** (`p_Holm6 = 1.0`, upfront Class III negative finding) with full post-hoc/exploratory disclosures, `Table 1A–6`, and `19 -> 15` lineage crosswalk.
- **Hygiene & Upcaster:** `upcast_report_to_v117` (retaining `v116..v106/v120` aliases); opt-in neutral kwargs in `abstention_mri.py` (`v1.1.6` defaults unchanged); `tests/test_omri_v1_0_6.py` expanded to **`20/20 OK`**.
- **Full `v1.1.6` Suite Retained:** `OMRI-ABSTENTION`, `OMRI-MULTITURN`, `QUANT v2`, Blind Forensics `F1–F6`, Auto-Slim v1.1, 3-Wave `O(1)` Transplant, 6-axis Honest Atlas, `SARIF 2.1.0` / GitHub Action (`uses: a-rk-on/omri@v1.1.7`), and zero-dependency `stdio` MCP Server (`omri --mode mcp`, `7` tools).

---

## Quickstart (`pip`, `cargo`, `GitHub Action` & `MCP`)

```bash
pip install "omri[scan]==1.1.7"

# 1. Full 8-Instrument + MULTITURN + ABSTENTION + KVCACHE-FRACTURE Single-Session Scan
omri --model Qwen/Qwen2.5-1.5B --dtype float16 --rate-distortion --verify-slim-recipe \
     --task-kernel --rag-kag-mri --cot-mri --agent-mri --quant-mri \
     --multiturn-mri --abstention-mri --kv-fracture-mri --out mri.json --out-html atlas.html

# 2. Forensics (F1-F6), Auto-Slim v1.1, Transplant Blueprint & Multi-Model Honest Atlas
omri --mode forensics --model Qwen/Qwen2.5-1.5B --layer-json mri.json --format sarif --out forensics.sarif
omri --mode slim --layer-json mri.json --tier balanced_prod --out slim_plan.json
omri --mode transplant --layer-json mri.json --target-mode pure_o1 --out transplant.json
omri --mode atlas-multi --reports mri.json --format md --out atlas.md --out-html atlas_multi.html

# 3. Deterministic CI/CD Gate (SARIF 2.1.0 / Markdown / JSON; exit 0=PASS, 2=BLOCK)
omri --mode check --after-json mri.json --policy examples/ci_policy_example.json --format sarif --out gate.sarif

# 4. Zero-Dependency MCP Server (`7` tools) & Companion Rust CLI
omri --mode mcp
cargo install omri --version "=1.1.7"
```

---

## CERN Zenodo DOI Registry & Self-Deposited Scientific Preprints (`#1 – #12`)

> **Publication Status Disclosure:** All twelve papers below are **self-deposited scientific preprints** (`CC-BY-4.0` manuscripts/datasets, `Apache-2.0` software) audited by multi-model adversarial LLM Consilium rounds and reproducible binary CI gates; they have **not** undergone external academic journal or conference peer review.

| Artifact | Permanent `Concept DOI` | Pinned `Version / Preprint DOI` | Canonical Repository Files |
| :--- | :---: | :---: | :--- |
| **`OMRI` Software Suite (`v1.1.7`)** | [`10.5281/zenodo.25320884`](https://doi.org/10.5281/zenodo.25320884) | [`10.5281/zenodo.25473508`](https://doi.org/10.5281/zenodo.25473508) (`v1.1.6` pinned; `v1.1.7` Zenodo DOI minting; `v1.1.6`: [`10.5281/zenodo.25473508`](https://doi.org/10.5281/zenodo.25473508); `v1.1.5`: [`10.5281/zenodo.25438902`](https://doi.org/10.5281/zenodo.25438902)) | `omri/` (`48` modules) · `tests/test_omri_v1_0_6.py` (`20/20 OK`) · [`notebooks/OMRI_v1_1_7_1Click_Suite_Replication.ipynb`](notebooks/OMRI_v1_1_7_1Click_Suite_Replication.ipynb) |
| **Preprint #12 (`OMRI-KVCACHE-FRACTURE`, `G=15`)** | [`10.5281/zenodo.25320884`](https://doi.org/10.5281/zenodo.25320884) | Archived in [`10.5281/zenodo.25473508`](https://doi.org/10.5281/zenodo.25473508) | [`PDF`](paper/OMRI_KVCACHE_FRACTURE_Paper12_Live_KV_vs_Weight_Quantization_Tomography_v1_1_7.pdf) · [`Markdown`](docs/OMRI_KVCACHE_FRACTURE_Paper12_Live_KV_vs_Weight_Quantization_Tomography.md) · [`LaTeX`](paper/omri_kvcache_fracture_live_kv_vs_weight_quant.tex) · [`Empirical JSON`](benchmarks/results/omri_paper12_kv_fracture_empirical.json) · [`Audit Packet`](docs/36b_OMRI_Paper12_External_Consilium_Packet_RU.md) |
| **Preprint #11 (`OMRI-ABSTENTION`, `G=15`)** | — | Archived in [`10.5281/zenodo.25473508`](https://doi.org/10.5281/zenodo.25473508) | `docs/OMRI_ABSTENTION_Paper11_*.md` · `paper/omri_abstention_*.tex` |
| **Preprint #10 (`OMRI-MULTITURN`, `G=15`)** | — | Archived in [`10.5281/zenodo.25438902`](https://doi.org/10.5281/zenodo.25438902) | `docs/OMRI_MULTITURN_Paper10_*.md` · `paper/omri_multiturn_*.tex` |
| **Preprint #9 (`OMRI-QUANT v2`, `G=15`)** | — | Archived in [`10.5281/zenodo.25433861`](https://doi.org/10.5281/zenodo.25433861) | `docs/OMRI_QUANT_v2_Paper9_*.md` · `paper/omri_quant_v2_*.tex` |
| **Preprint #1 (`OMRI` Layer MRI `1–5`)** | — | [`10.5281/zenodo.25321036`](https://doi.org/10.5281/zenodo.25321036) | [`docs/OMRI_Paper1_Layer_MRI.md`](docs/OMRI_Paper1_Layer_MRI.md) · [`paper/arkon_v1_0_6_universal_neural_mri.tex`](paper/arkon_v1_0_6_universal_neural_mri.tex) |
| **Preprint #2 (`OMRI-KV` Live Cache MRI)** | — | [`10.5281/zenodo.25321394`](https://doi.org/10.5281/zenodo.25321394) | [`docs/OMRI_KV_Paper2_Live_Cache_MRI.md`](docs/OMRI_KV_Paper2_Live_Cache_MRI.md) · [`paper/omri_kv_live_cache_tomography.tex`](paper/omri_kv_live_cache_tomography.tex) |
| **Preprints #3–#5 (`OMRI-TK`, `FA`, `RK`)** | — | Archived in [`10.5281/zenodo.25372912`](https://doi.org/10.5281/zenodo.25372912) | `docs/OMRI_{TK,FA,RK}_Paper*.md` · `paper/omri_{tk,fa,rk}_*.tex` |
| **Preprints #6–#8 (`OMRI-COT`, `AGENT`, `QUANT/CI`)** | — | Archived in [`10.5281/zenodo.25387173`](https://doi.org/10.5281/zenodo.25387173) | `docs/OMRI_{COT,AGENT,QUANT}_Paper*.md` · `paper/omri_{cot,agent,quant}_*.tex` |

Released `2026-12-21 UTC` by **Mike Mantush** ([ORCID `0009-0004-8539-6661`](https://orcid.org/0009-0004-8539-6661)), **Arkon Research**.

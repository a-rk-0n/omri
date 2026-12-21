# `OMRI` (`Open LLM MRI`) v1.1.8 — Full Mechanistic LLM MRI, `OMRI-KVCACHE-COMPETENT-2K`, `OMRI-KVCACHE-FRACTURE`, `OMRI-ABSTENTION`, `OMRI-MULTITURN`, `QUANT v2`, Forensics, Auto-Slim, Transplant, Honest Atlas, SARIF CI Gate & MCP Suite

[![CI](https://github.com/a-rk-on/omri/actions/workflows/ci.yml/badge.svg)](https://github.com/a-rk-on/omri/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/badge/PyPI-omri%3D%3D1.1.8-blue)](https://pypi.org/project/omri/1.1.8/)
[![crates.io](https://img.shields.io/badge/crates.io-omri%3D%3D1.1.8-orange)](https://crates.io/crates/omri)
[![CERN Zenodo DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25478027.svg)](https://doi.org/10.5281/zenodo.25478027)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-green.svg)](LICENSE)

> **`Science ≈ Result(Criticism) | Honesty, Reproducibility, Openness`**  
> **Website:** https://a-rk-on.github.io/#section-omri · **Concept DOI (latest):** [`10.5281/zenodo.25320884`](https://doi.org/10.5281/zenodo.25320884) · **Pinned Version DOI:** [`10.5281/zenodo.25478027`](https://doi.org/10.5281/zenodo.25478027) (`v1.1.7` pinned; `v1.1.8` Zenodo DOI minting)

---

## What's New in `OMRI v1.1.8` (`49` Python Modules, Pure `NumPy` Core)

- **`omri.instruments.kv_competent_mri` (Preprint #13: `OMRI-KVCACHE-COMPETENT-2K`, `--kv-competent-mri`, `--kv-competent-jsonl`):**
  - Balanced 4-shot two-record active-selector revision (`Hamming == 1`, `dL == 0`, diverse neutral archival log filler, disjoint `gate` / `eval` splits across `T_short = 512 LATE`, `T_long = 1536 LATE`, and `T_long = 1536 EARLY`).
  - Complete `2x2` single-axis KV-cache quantization factorial (`Q00 KIVI`, `Q10 K_tok+V_tok`, `Q01 K_ch+V_ch`, `Q11 K_tok+V_ch`) plus bitwise-untouched `k_only4` / `v_only4` native-partner controls (`19/19` models / `G = 15` lineages, `31,505` deterministic `Tesla T4` forward calls, `chain_err <= 8.882e-15` nats, `0.0` no-op drift on `G_0kv = 2`).
  - Exact matched-byte eviction parity (`StreamingLLM`, `H2O`, `SnapKV` vs `KIVI-INT4` exact per-layer byte budget including FP16 scale/ZP & `r_keep = 32` in each model's own storage dtype; `16/17` models `byte_slack = 0/0` B/layer, `pythia-2.8b` `0/8,192` B/layer `0.17%`).
  - Pre-specified `Holm(3)` with automatic `<7`-lineage downgrade (`1/19` passed dual `>= 45/64` competence gate -> upfront Class III `DOWNGRADED_DESCRIPTIVE_LT7_LINEAGES`), intersection-union `TOST` (`±0.10 nats`, `±3.0 pp`), ordinary lineage `LOFO-CV` (`lambda = 1.0`, dropping vacuous `n_cal = 5` conformal claims), and `audit_custom_kv_competent_jsonl`.
- **Canonical Test Alias & Suite (`21/21 OK`):** `tests/test_omri_suite.py` (wrapping `tests/test_omri_v1_0_6.py`, adding `test_21_paper13_kv_competent_single_axis_and_eviction`) + `upcast_report_to_v118` (retaining `v117..v106/v120` aliases).
- **Full `v1.1.7` Suite Retained:** `OMRI-KVCACHE-FRACTURE`, `OMRI-ABSTENTION`, `OMRI-MULTITURN`, `QUANT v2`, Blind Forensics `F1–F6`, Auto-Slim v1.1, 3-Wave `O(1)` Transplant, 6-axis Honest Atlas, `SARIF 2.1.0` / GitHub Action (`uses: a-rk-on/omri@v1.1.8`), and zero-dependency `stdio` MCP Server (`omri --mode mcp`, `7` tools).

---

## Quickstart (`pip`, `cargo`, `GitHub Action` & `MCP`)

```bash
pip install "omri[scan]==1.1.8"

# 1. Full 8-Instrument + MULTITURN + ABSTENTION + KVCACHE-FRACTURE + KVCACHE-COMPETENT-2K Scan
omri --model Qwen/Qwen2.5-1.5B --dtype bfloat16 --rate-distortion --verify-slim-recipe \
     --task-kernel --rag-kag-mri --cot-mri --agent-mri --quant-mri \
     --multiturn-mri --abstention-mri --kv-fracture-mri --kv-competent-mri \
     --out mri.json --out-html atlas.html

# 2. Forensics (F1-F6), Auto-Slim v1.1, Transplant Blueprint & Multi-Model Honest Atlas
omri --mode forensics --model Qwen/Qwen2.5-1.5B --layer-json mri.json --format sarif --out forensics.sarif
omri --mode slim --layer-json mri.json --tier balanced_prod --out slim_plan.json
omri --mode transplant --layer-json mri.json --target-mode pure_o1 --out transplant.json
omri --mode atlas-multi --reports mri.json --format md --out atlas.md --out-html atlas_multi.html

# 3. Deterministic CI/CD Gate (SARIF 2.1.0 / Markdown / JSON; exit 0=PASS, 2=BLOCK)
omri --mode check --after-json mri.json --policy examples/ci_policy_example.json --format sarif --out gate.sarif

# 4. Zero-Dependency MCP Server (`7` tools) & Companion Rust CLI
omri --mode mcp
cargo install omri --version "=1.1.8"
```

---

## CERN Zenodo DOI Registry & Self-Deposited Scientific Preprints (`#1 – #13`)

> **Publication Status Disclosure:** All thirteen papers below are **self-deposited scientific preprints** (`CC-BY-4.0` manuscripts/datasets, `Apache-2.0` software) audited by multi-model adversarial LLM Consilium rounds and reproducible binary CI gates; they have **not** undergone external academic journal or conference peer review.

| Artifact | Permanent `Concept DOI` | Pinned `Version / Preprint DOI` | Canonical Repository Files |
| :--- | :---: | :---: | :--- |
| **`OMRI` Software Suite (`v1.1.8`)** | [`10.5281/zenodo.25320884`](https://doi.org/10.5281/zenodo.25320884) | [`10.5281/zenodo.25478027`](https://doi.org/10.5281/zenodo.25478027) (`v1.1.7` pinned; `v1.1.8` Zenodo DOI minting; `v1.1.7`: [`10.5281/zenodo.25478027`](https://doi.org/10.5281/zenodo.25478027); `v1.1.6`: [`10.5281/zenodo.25473508`](https://doi.org/10.5281/zenodo.25473508)) | `omri/` (`49` modules) · `tests/test_omri_suite.py` (`21/21 OK`) · [`notebooks/OMRI_v1_1_8_1Click_Suite_Replication.ipynb`](notebooks/OMRI_v1_1_8_1Click_Suite_Replication.ipynb) |
| **Preprint #13 (`OMRI-KVCACHE-COMPETENT-2K`, `G=15`)** | [`10.5281/zenodo.25320884`](https://doi.org/10.5281/zenodo.25320884) | Archived in [`10.5281/zenodo.25478027`](https://doi.org/10.5281/zenodo.25478027) | [`PDF`](paper/OMRI_KVCACHE_COMPETENT_2K_Paper13_Single_Axis_KV_Factorial_and_Matched_Byte_Eviction_v1_1_8.pdf) · [`Markdown`](docs/OMRI_KVCACHE_COMPETENT_2K_Paper13_Single_Axis_KV_Factorial_and_Matched_Byte_Eviction.md) · [`LaTeX`](paper/omri_kvcache_competent_2k_single_axis_and_eviction.tex) · [`Empirical JSON`](benchmarks/results/omri_paper13_kv_competent_empirical.json) · [`Prespec`](benchmarks/results/omri_paper13_prespec.json) · [`Audit Packet`](docs/37b_OMRI_Paper13_External_Consilium_Packet_RU.md) |
| **Preprint #12 (`OMRI-KVCACHE-FRACTURE`, `G=15`)** | — | Archived in [`10.5281/zenodo.25478027`](https://doi.org/10.5281/zenodo.25478027) | `docs/OMRI_KVCACHE_FRACTURE_Paper12_*.md` · `paper/omri_kvcache_fracture_*.tex` |
| **Preprint #11 (`OMRI-ABSTENTION`, `G=15`)** | — | Archived in [`10.5281/zenodo.25473508`](https://doi.org/10.5281/zenodo.25473508) | `docs/OMRI_ABSTENTION_Paper11_*.md` · `paper/omri_abstention_*.tex` |
| **Preprint #10 (`OMRI-MULTITURN`, `G=15`)** | — | Archived in [`10.5281/zenodo.25438902`](https://doi.org/10.5281/zenodo.25438902) | `docs/OMRI_MULTITURN_Paper10_*.md` · `paper/omri_multiturn_*.tex` |
| **Preprint #9 (`OMRI-QUANT v2`, `G=15`)** | — | Archived in [`10.5281/zenodo.25433861`](https://doi.org/10.5281/zenodo.25433861) | `docs/OMRI_QUANT_v2_Paper9_*.md` · `paper/omri_quant_v2_*.tex` |
| **Preprint #1 (`OMRI` Layer MRI `1–5`)** | — | [`10.5281/zenodo.25321036`](https://doi.org/10.5281/zenodo.25321036) | [`docs/OMRI_Paper1_Layer_MRI.md`](docs/OMRI_Paper1_Layer_MRI.md) · [`paper/arkon_v1_0_6_universal_neural_mri.tex`](paper/arkon_v1_0_6_universal_neural_mri.tex) |
| **Preprint #2 (`OMRI-KV` Live Cache MRI)** | — | [`10.5281/zenodo.25321394`](https://doi.org/10.5281/zenodo.25321394) | [`docs/OMRI_KV_Paper2_Live_Cache_MRI.md`](docs/OMRI_KV_Paper2_Live_Cache_MRI.md) · [`paper/omri_kv_live_cache_tomography.tex`](paper/omri_kv_live_cache_tomography.tex) |
| **Preprints #3–#5 (`OMRI-TK`, `FA`, `RK`)** | — | Archived in [`10.5281/zenodo.25372912`](https://doi.org/10.5281/zenodo.25372912) | `docs/OMRI_{TK,FA,RK}_Paper*.md` · `paper/omri_{tk,fa,rk}_*.tex` |
| **Preprints #6–#8 (`OMRI-COT`, `AGENT`, `QUANT/CI`)** | — | Archived in [`10.5281/zenodo.25387173`](https://doi.org/10.5281/zenodo.25387173) | `docs/OMRI_{COT,AGENT,QUANT}_Paper*.md` · `paper/omri_{cot,agent,quant}_*.tex` |

Released `2026-12-21 UTC` by **Mike Mantush** ([ORCID `0009-0004-8539-6661`](https://orcid.org/0009-0004-8539-6661)), **Arkon Research**.

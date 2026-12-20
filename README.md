# `OMRI` (`Open LLM MRI`) v1.1.5 — Full Mechanistic LLM MRI, `OMRI-MULTITURN` Dialogue State Revision & Stale-Echo Tomography, `QUANT v2`, Forensics, Auto-Slim, Transplant, Honest Atlas, SARIF CI Gate & MCP Suite

[![CI](https://github.com/a-rk-on/omri/actions/workflows/ci.yml/badge.svg)](https://github.com/a-rk-on/omri/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/badge/PyPI-omri%3D%3D1.1.5-blue)](https://pypi.org/project/omri/1.1.5/)
[![crates.io](https://img.shields.io/badge/crates.io-omri%3D%3D1.1.5-orange)](https://crates.io/crates/omri)
[![CERN Zenodo DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25433861.svg)](https://doi.org/10.5281/zenodo.25433861)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-green.svg)](LICENSE)

> **`Science ≈ Result(Criticism) | Honesty, Reproducibility, Openness`**  
> **Website:** https://a-rk-on.github.io/#section-omri · **Concept DOI (latest):** [`10.5281/zenodo.25320884`](https://doi.org/10.5281/zenodo.25320884) · **Pinned Version DOI:** [`10.5281/zenodo.25433861`](https://doi.org/10.5281/zenodo.25433861) (`v1.1.4` pinned; `v1.1.5` Zenodo DOI minting)

---

## What's New in `OMRI v1.1.5` (`46` Python Modules, Pure `NumPy` Core)

- **`omri.instruments.multiturn_mri` (Preprint #10: `OMRI-MULTITURN`, `--multiturn-mri`, `--multiturn-jsonl`):**
  - `decompose_multiturn_subspace_kl`: exact `FP64` `V_stale ⊔ V_updated ⊔ V_other` Kullback–Cover–Thomas chain-rule partition (`max err = 5.329e-15` nats across `19,608` `Tesla T4` evaluations).
  - Dual token-exact `Hamming == 1` counterfactual patches (`Y -> Z` update revision & `X -> X'` stale echo), left-padded `2³` Yates factorial cube (`0.0%` within-tokenizer geometry spread), `uncontested_1slot_binding` competence control (`100.0%` on `19/19`), fixed-length `short_lag`/`long_lag` sweep (**`15/15 > 0` unanimous lag-induced stale echo** in both `FP16` and `NF4`), `LOFO-CV` Ridge (`evaluate_multiturn_lomo_lofo_cv`), and custom transcript auditor (`audit_custom_multiturn_jsonl`).
  - Upfront Class III honest negative findings: cohort-level `Module B (NF4 - FP16)` null (`p_H4 = 1.000`) masking `+29.17 pp` to `-27.08 pp` individual swings, `LOFO-CV` `4/12` on `stale_S` (`0/12` on `Acc%`, `B4` stale-echo dominance), `B3` degeneracy, and `n = 2` pure-`O(1)` caveat.
- **Fixes & Hardening:** `omri/instruments/kv_mri.py` (`preferred_cache_kwarg(model)` deprecation fix) and `omri/instruments/quant_v2.py` (strict input validation + dynamic `ece_{n_bins}bin`).
- **Full `v1.1.4` Suite Retained:** `QUANT v2` Operator Shapley & Margin Calibration, Blind Forensics `F1–F6` (`--mode forensics`), Auto-Slim v1.1 (`--mode slim`), 3-Wave `O(1)` Transplant (`--mode transplant`), 6-axis Honest Atlas (`--mode atlas-multi`), `SARIF 2.1.0` / GitHub Action (`uses: a-rk-on/omri@v1.1.5`), and zero-dependency `stdio` MCP Server (`omri --mode mcp`, `7` tools).

---

## Quickstart (`pip`, `cargo`, `GitHub Action` & `MCP`)

```bash
pip install "omri[scan]==1.1.5"

# 1. Full 8-Instrument + OMRI-MULTITURN Single-Session Scan + Offline HTML5/SVG Atlas
omri --model Qwen/Qwen2.5-1.5B --dtype float16 --rate-distortion --verify-slim-recipe \
     --task-kernel --rag-kag-mri --cot-mri --agent-mri --quant-mri --multiturn-mri \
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
cargo install omri --version "=1.1.5"
```

---

## CERN Zenodo DOI Registry & Self-Deposited Scientific Preprints (`#1 – #10`)

> **Publication Status Disclosure:** All ten papers below are **self-deposited scientific preprints** (`CC-BY-4.0` manuscripts/datasets, `Apache-2.0` software) audited by multi-model adversarial LLM Consilium rounds and reproducible binary CI gates; they have **not** undergone external academic journal or conference peer review.

| Artifact | Permanent `Concept DOI` | Pinned `Version / Preprint DOI` | Canonical Repository Files |
| :--- | :---: | :---: | :--- |
| **`OMRI` Software Suite (`v1.1.5`)** | [`10.5281/zenodo.25320884`](https://doi.org/10.5281/zenodo.25320884) | [`10.5281/zenodo.25433861`](https://doi.org/10.5281/zenodo.25433861) (`v1.1.4` pinned; `v1.1.5` Zenodo DOI minting; `v1.1.4`: [`10.5281/zenodo.25433861`](https://doi.org/10.5281/zenodo.25433861); `v1.1.3`: [`10.5281/zenodo.25428441`](https://doi.org/10.5281/zenodo.25428441)) | `omri/` (`46` modules) · `tests/test_omri_v1_0_6.py` (`18/18 OK`) · [`notebooks/OMRI_v1_1_5_1Click_Suite_Replication.ipynb`](notebooks/OMRI_v1_1_5_1Click_Suite_Replication.ipynb) |
| **Preprint #10 (`OMRI-MULTITURN`, `G=15`)** | [`10.5281/zenodo.25320884`](https://doi.org/10.5281/zenodo.25320884) | Archived in [`10.5281/zenodo.25433861`](https://doi.org/10.5281/zenodo.25433861) | [`PDF`](paper/OMRI_MULTITURN_Paper10_Dialogue_State_Revision_and_Stale_Echo_Tomography_v1_1_5.pdf) · [`Markdown`](docs/OMRI_MULTITURN_Paper10_Dialogue_State_Revision_and_Stale_Echo_Tomography.md) · [`LaTeX`](paper/omri_multiturn_state_revision_and_stale_echo.tex) · [`Empirical JSON`](benchmarks/results/omri_paper10_multiturn_mri_empirical.json) · [`Audit Packet`](docs/34b_OMRI_Paper10_External_Consilium_Packet_RU.md) |
| **Preprint #9 (`OMRI-QUANT v2`, `G=15`)** | — | Archived in [`10.5281/zenodo.25433861`](https://doi.org/10.5281/zenodo.25433861) | `docs/OMRI_QUANT_v2_Paper9_*.md` · `paper/omri_quant_v2_*.tex` |
| **Preprint #1 (`OMRI` Layer MRI `1–5`)** | — | [`10.5281/zenodo.25321036`](https://doi.org/10.5281/zenodo.25321036) | [`docs/OMRI_Paper1_Layer_MRI.md`](docs/OMRI_Paper1_Layer_MRI.md) · [`paper/arkon_v1_0_6_universal_neural_mri.tex`](paper/arkon_v1_0_6_universal_neural_mri.tex) |
| **Preprint #2 (`OMRI-KV` Live Cache MRI)** | — | [`10.5281/zenodo.25321394`](https://doi.org/10.5281/zenodo.25321394) | [`docs/OMRI_KV_Paper2_Live_Cache_MRI.md`](docs/OMRI_KV_Paper2_Live_Cache_MRI.md) · [`paper/omri_kv_live_cache_tomography.tex`](paper/omri_kv_live_cache_tomography.tex) |
| **Preprints #3–#5 (`OMRI-TK`, `FA`, `RK`)** | — | Archived in [`10.5281/zenodo.25372912`](https://doi.org/10.5281/zenodo.25372912) | `docs/OMRI_{TK,FA,RK}_Paper*.md` · `paper/omri_{tk,fa,rk}_*.tex` |
| **Preprints #6–#8 (`OMRI-COT`, `AGENT`, `QUANT/CI`)** | — | Archived in [`10.5281/zenodo.25387173`](https://doi.org/10.5281/zenodo.25387173) | `docs/OMRI_{COT,AGENT,QUANT}_Paper*.md` · `paper/omri_{cot,agent,quant}_*.tex` |

Released `2026-12-20 UTC` by **Mike Mantush** ([ORCID `0009-0004-8539-6661`](https://orcid.org/0009-0004-8539-6661)), **Arkon Research**.

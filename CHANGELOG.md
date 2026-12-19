# Changelog

All notable changes to **`OMRI` (`Open LLM MRI`)** are documented in this file.
Versioning follows strict sequential Semantic Versioning (`1.0.5 -> 1.0.6 -> 1.1.0 -> 1.1.1 -> 1.1.2`).

---

## [`1.1.2`] — 2026-12-19

**CERN Zenodo:** Concept DOI [`10.5281/zenodo.25320884`](https://doi.org/10.5281/zenodo.25320884) · Version DOI [`10.5281/zenodo.25427152`](https://doi.org/10.5281/zenodo.25427152) (`v1.1.2` minted & HTTP-200 verified; previous `v1.1.1`: [`10.5281/zenodo.25387173`](https://doi.org/10.5281/zenodo.25387173))

### Fixed & Polished
- **Single-source version stamping:** Replaced hardcoded `"instrument_version": "1.1.0"` / `"1.1.1"` literals inside `omri/instruments/{agent_mri,cot_mri,rag_kag_mri,quant_mri}.py` with `omri._version.__version__` (`"1.1.2"`).
- **Schema upcaster & docstring hygiene:** Added `upcast_report_to_v112` (retaining backward-compatible aliases `upcast_report_to_v111`, `upcast_report_to_v110`, `upcast_report_to_v106`, and `upcast_report_to_v120`), refreshed stale `v1.0.6`/`v1.1.0` docstrings across `omri/`, and preserved `"schema": "omri.deployable_kv_patch.v1.0.6"` in `omri/recipes/rope_repair.py` for patch compatibility.
- **Accurate module inventory:** Updated documentation to reflect all `37` Python modules in `omri/` (`8` diagnostic instruments).

### Added (Ecosystem, CI & Reproducibility)
- **Automated Push/PR CI (`.github/workflows/ci.yml`):** Matrix testing on Python `3.10`, `3.12`, and `3.13` (`unittest`, PEP-701 f-string AST check, wheel/sdist build, isolated `cwd="/"` CLI `--version` and `--mode check` smoke), plus Rust `cargo check` and `cargo test`.
- **Community & Security Files:** Added `CHANGELOG.md`, `CONTRIBUTING.md`, `SECURITY.md`, minimal non-root `Dockerfile` (`python:3.12-slim`), and `examples/ci_policy_example.json`.
- **New `v1.1.2` 1-Click 8-Instrument Replication Notebook:** Added `notebooks/OMRI_v1_1_2_1Click_8Instrument_Replication.ipynb` installing strictly from official PyPI (`pip install "omri[scan]==1.1.2"`) and verifying all 8 instruments plus `omri --mode check` exit codes `0` and `2` on `Tesla T4` (retaining `OMRI_v1_0_6_1Click_ThirdParty_Replication.ipynb` untouched for historical Preprints `#1/#2` reproducibility).

---

## [`1.1.1`] — 2026-12-18

**CERN Zenodo Version DOI:** [`10.5281/zenodo.25387173`](https://doi.org/10.5281/zenodo.25387173)

- Integrated **Preprint #6 (`OMRI-COT`)**, **Preprint #7 (`OMRI-AGENT`)**, and **Preprint #8 (`OMRI-QUANT` & `OMRI-CI`)** into the unified 8-instrument suite (`--cot-mri`, `--cot-jsonl`, `--agent-mri`, `--agent-jsonl`, `--quant-mri`, `--quant-scheme`, `--mode check`).
- Exact rational recovery ratios (`k_correct / n_trials`), strict `target_quant_candidate` lookup, and `drop_u <= 1e-9` guard inside `evaluate_omri_ci_policy_gate`.
- Fixed `SplitRegistry.audit_certificate()` for small `n_kv_probes` (`n_kv_probes` field + `kv_eval_off >= 32` floor) with regression test.
- Verified `13/13` unit tests and `10/10` binary CI gates on clean-room `NVIDIA Tesla T4`.

---

## [`1.1.0`] — 2026-12-17

**CERN Zenodo Version DOI:** [`10.5281/zenodo.25372912`](https://doi.org/10.5281/zenodo.25372912)

- Integrated **Preprint #3 (`OMRI-TK`)**, **Preprint #4 (`OMRI-FA`)**, and **Preprint #5 (`OMRI-RK`)** (`--task-kernel`, `--rag-kag-mri`, `--rag-jsonl`).
- Added `ModelSession.forward_prompts_last_logits_lmin` bit-exact zero-padding batched prefill accelerator (`7.30x` speedup on `Tesla T4`).
- Extended `HTML5/SVG` Atlas renderer and `Diff v2` regression detectors for `RAG/KAG`.

---

## [`1.0.6`] — 2026-12-16

**CERN Zenodo Version DOI:** [`10.5281/zenodo.25330409`](https://doi.org/10.5281/zenodo.25330409)

- Refactored modular `omri/` package (`ModelSession`, universal `CacheAdapter`, `VerifiedSnapshot`, zero-cost `b_K`/`k_norm gamma` repairs, Lagrangian Pareto KV allocator, `Split-Conformal`, offline `HTML5/SVG` Atlas, `Diff v2`).
- Added `notebooks/OMRI_v1_0_6_1Click_ThirdParty_Replication.ipynb` verified end-to-end on `Tesla T4`.

---

## [`1.0.5`] — 2026-12-15

**CERN Zenodo Version DOI:** [`10.5281/zenodo.25320885`](https://doi.org/10.5281/zenodo.25320885)

- Initial public archival snapshot accompanying self-deposited **Preprint #1 (`OMRI` Levels `1–5`)** ([`10.5281/zenodo.25321036`](https://doi.org/10.5281/zenodo.25321036)) and **Preprint #2 (`OMRI-KV` Levels `KV-0..KV-3`)** ([`10.5281/zenodo.25321394`](https://doi.org/10.5281/zenodo.25321394)).

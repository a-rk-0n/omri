# `OMRI` (`Open LLM MRI`) v1.2.8 — Full 25-Module Mechanistic LLM MRI (`Preprints #1–#22`), `OMRI-HEAD-SYNC-VS-ADAKV`, `OMRI-PERHEAD-AND-SPAN-KV`, Forensics, Auto-Slim, Transplant, Atlas, SARIF CI Gate & MCP Suite

[![CI](https://github.com/a-rk-on/omri/actions/workflows/ci.yml/badge.svg)](https://github.com/a-rk-on/omri/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/badge/PyPI-omri%3D%3D1.2.8-blue)](https://pypi.org/project/omri/1.2.8/)
[![crates.io](https://img.shields.io/badge/crates.io-omri%3D%3D1.2.8-orange)](https://crates.io/crates/omri)
[![CERN Zenodo DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25650157.svg)](https://doi.org/10.5281/zenodo.25650157)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-green.svg)](LICENSE)

> **`Science ≈ Result(Criticism) | Honesty, Reproducibility, Openness`**  
> **Website:** https://a-rk-on.github.io/#section-omri · **Concept DOI (latest):** [`10.5281/zenodo.25320884`](https://doi.org/10.5281/zenodo.25320884) · **Pinned Version DOI:** [`10.5281/zenodo.25650157`](https://doi.org/10.5281/zenodo.25650157) (`v1.2.8`)

---

## What's New in `OMRI v1.2.8` (`58` Python Modules, `25` Instrument Modules, `24` Binary CI Gates, `31/31` Canonical Tests)

- **`OMRI-HEAD-SYNC-VS-ADAKV` (Preprint #22 — `omri.instruments.head_sync_adakv_mri`, `--head-sync-adakv-mri`, `--head-sync-adakv-jsonl`):**
  - Target-pinned `2×2` `[Background × Target]` causal-mediation counterfactuals (`role='mechanistic_oracle'`, holding per-head binary target survival identical at `0.0` target-retention difference while verifying `own_head_mid_mass(PP) >= own_head_mid_mass(SP)`) isolating cross-head background subspace desynchronization from target-multiplicity loss.
  - Matched-active-byte (`4 · L · H_kv · 502 · D`, `0` active-byte delta across all `8` arms) zero-oracle `Ada-KV` (`α ∈ {0.25, 0.50}`, explicit 4D additive GQA mask verified 3 ways in situ against unpadded attention & poisoned padding, transparently disclosing both `active_payload_bytes` and `padded_dense_bytes`) and scale-invariant dense `[1, H_kv, 502, D]` `consensus_lam05_w32_avg5_502` (`0` padding, `0` custom mask), evaluated across `22` zero-offload Colab `Tesla T4 (sm_75)` models (`1` shared `pip_freeze_sha256`, `21/21` in-situ `torch.profiler`).
- **Full Suite Integration:** `24` binary CI gates (`head_sync_adakv_conservation_pass`), `Diff v2` (`HEAD_SYNC_ADAKV_EVICTION_DRIFT`), `HTML5 Atlas` (`#9–#22`), `OMRI-CI` (`max_head_sync_adakv_vs_shared_dkl_nats`), `MCP` (`7` tools, `25` instruments), and `upcast_report_to_v128`.

---

## Quickstart (`pip`, `cargo` & `MCP`)

```bash
pip install "omri[scan]==1.2.8"
omri --model Qwen/Qwen3-4B --dtype float16 --head-sync-adakv-mri --out mri.json --out-html atlas.html
cargo install omri --version "=1.2.8"
```

---

## Standalone CERN Zenodo Preprint DOIs (`#1 – #22`, `CC-BY-4.0`)

> **Publication Status Disclosure:** All twenty-two papers below are **self-deposited scientific preprints** (`CC-BY-4.0` manuscripts/datasets, `Apache-2.0` software); they have **not** undergone external academic journal or conference peer review.

| # | Code | Preprint DOI |
| :---: | :--- | :---: |
| **22** | `OMRI-HEAD-SYNC-VS-ADAKV` (`v1.2.8`) | [`10.5281/zenodo.25650166`](https://doi.org/10.5281/zenodo.25650166) (Concept [`10.5281/zenodo.25650165`](https://doi.org/10.5281/zenodo.25650165)) |
| **21** | `OMRI-PERHEAD-AND-SPAN-KV (`v1.2.7`)` | [`10.5281/zenodo.25635691`](https://doi.org/10.5281/zenodo.25635691) |
| **20** | `OMRI-EVICT-POLICY-X-SCRIPT (`v1.2.6`)` | [`10.5281/zenodo.25626007`](https://doi.org/10.5281/zenodo.25626007) |
| **19** | `OMRI-SCRIPT-SALIENT-2X2 (`v1.2.5`)` | [`10.5281/zenodo.25618457`](https://doi.org/10.5281/zenodo.25618457) |
| **18** | `OMRI-MULTILINGUAL (`v1.2.4/v2`)` | [`10.5281/zenodo.25613791`](https://doi.org/10.5281/zenodo.25613791) |
| **17** | `OMRI-ISOLATED-RECENT-SWEEP (`v1.2.2`)` | [`10.5281/zenodo.25584636`](https://doi.org/10.5281/zenodo.25584636) |
| **16** | `OMRI-KVCACHE-PACKED-INT4 (`v1.2.1`)` | [`10.5281/zenodo.25575563`](https://doi.org/10.5281/zenodo.25575563) |
| **15** | `OMRI-EVICT-RETENTION-LOG (`v1.2.0`)` | [`10.5281/zenodo.25577490`](https://doi.org/10.5281/zenodo.25577490) |
| **14** | `OMRI-KVCACHE-CONFIRM-7B (`v1.1.9`)` | [`10.5281/zenodo.25577345`](https://doi.org/10.5281/zenodo.25577345) |
| **13** | `OMRI-KVCACHE-COMPETENT-2K (`v1.1.8`)` | [`10.5281/zenodo.25577109`](https://doi.org/10.5281/zenodo.25577109) |
| **12** | `OMRI-KVCACHE-FRACTURE (`v1.1.7`)` | [`10.5281/zenodo.25576978`](https://doi.org/10.5281/zenodo.25576978) |
| **11** | `OMRI-ABSTENTION (`v1.1.6`)` | [`10.5281/zenodo.25576755`](https://doi.org/10.5281/zenodo.25576755) |
| **10** | `OMRI-MULTITURN (`v1.1.5`)` | [`10.5281/zenodo.25576734`](https://doi.org/10.5281/zenodo.25576734) |
| **9** | `OMRI-QUANT v2 (`v1.1.4`)` | [`10.5281/zenodo.25576668`](https://doi.org/10.5281/zenodo.25576668) |
| **8** | `OMRI-QUANT / CI (`v1.1.1`)` | [`10.5281/zenodo.25576484`](https://doi.org/10.5281/zenodo.25576484) |
| **7** | `OMRI-AGENT (`v1.1.1`)` | [`10.5281/zenodo.25576418`](https://doi.org/10.5281/zenodo.25576418) |
| **6** | `OMRI-COT (`v1.1.1`)` | [`10.5281/zenodo.25576324`](https://doi.org/10.5281/zenodo.25576324) |
| **5** | `OMRI-RK (`v1.1.0`)` | [`10.5281/zenodo.25576230`](https://doi.org/10.5281/zenodo.25576230) |
| **4** | `OMRI-FA (`v1.1.0`)` | [`10.5281/zenodo.25576121`](https://doi.org/10.5281/zenodo.25576121) |
| **3** | `OMRI-TK (`v1.1.0`)` | [`10.5281/zenodo.25575934`](https://doi.org/10.5281/zenodo.25575934) |
| **2** | `OMRI-KV (`v1.0.5`)` | [`10.5281/zenodo.25321394`](https://doi.org/10.5281/zenodo.25321394) |
| **1** | `Layer MRI (`v1.0.5`)` | [`10.5281/zenodo.25321036`](https://doi.org/10.5281/zenodo.25321036) |

Released `2026-12-26 UTC` by **Mike Mantush** ([ORCID `0009-0004-8539-6661`](https://orcid.org/0009-0004-8539-6661)), **Arkon Research**.

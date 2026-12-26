# `OMRI` (`Open LLM MRI`) v1.2.9 — Full 26-Module Mechanistic LLM MRI (`Preprints #1–#23`), `OMRI-CONSENSUS-PYRAMID-PHYSMEM`, `OMRI-HEAD-SYNC-VS-ADAKV`, Forensics, Auto-Slim, Transplant, Atlas, SARIF CI Gate & MCP Suite

[![CI](https://github.com/a-rk-on/omri/actions/workflows/ci.yml/badge.svg)](https://github.com/a-rk-on/omri/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/badge/PyPI-omri%3D%3D1.2.9-blue)](https://pypi.org/project/omri/1.2.9/)
[![crates.io](https://img.shields.io/badge/crates.io-omri%3D%3D1.2.9-orange)](https://crates.io/crates/omri)
[![CERN Zenodo DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25657326.svg)](https://doi.org/10.5281/zenodo.25657326)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-green.svg)](LICENSE)

> **`Science ≈ Result(Criticism) | Honesty, Reproducibility, Openness`**  
> **Website:** https://a-rk-on.github.io/#section-omri · **Concept DOI (latest):** [`10.5281/zenodo.25320884`](https://doi.org/10.5281/zenodo.25320884) · **Pinned Version DOI:** [`10.5281/zenodo.25657326`](https://doi.org/10.5281/zenodo.25657326) (`v1.2.9`)

---

## What's New in `OMRI v1.2.9` (`59` Python Modules, `26` Instrument Modules, `25` Binary CI Gates, `32/32` Canonical Tests)

- **`OMRI-CONSENSUS-PYRAMID-PHYSMEM` (Preprint #23 — `omri.instruments.consensus_pyramid_mri`, `--consensus-pyramid-mri`, `--consensus-pyramid-jsonl`):**
  - 100% deployable zero-oracle `Holm(3)` (`0` oracle arms, fresh held-out seed `20270123`) comparing dense `[1, H_kv, 502, D]` `consensus_lam05_w32_avg5_502` vs. ragged `adakv_w32_avg5_a25_502`, `Ada-KV` vs. rectangular physical-byte-matched `shared_layer_padded_matched` (`4 * sum_l H_kv * D * M_l`), and exact zero-repair symmetric integer PyramidKV-inspired funnel `pyramid_kv_shared_502` vs. `shared_layer_502`, evaluated across `23` zero-offload Colab `Tesla T4 (sm_75)` models (`1` shared `pip_freeze_sha256`, `22/22` in-situ `torch.profiler`).
  - Strictly cordoned Block-2 `5×5` stratum-matched `sync_stratum_rand_bg_502` vs. `desync_stratum_rand_bg_502` (`0.0` target-retention diff) plus observational `Delta log Z_l` / post-`W_O` `R_coh` and exploratory HuggingFace `DynamicCache` CUDA decode latency.
- **Full Suite Integration:** `25` binary CI gates (`consensus_pyramid_conservation_pass`), `Diff v2` (`CONSENSUS_PYRAMID_EVICTION_DRIFT`), `HTML5 Atlas` (`#9–#23`), `OMRI-CI` (`max_consensus_vs_adakv_dkl_nats`), `MCP` (`7` tools, `26` instruments), and `upcast_report_to_v129`.

---

## Quickstart (`pip`, `cargo` & `MCP`)

```bash
pip install "omri[scan]==1.2.9"
omri --model Qwen/Qwen3-4B --dtype float16 --consensus-pyramid-mri --out mri.json --out-html atlas.html
cargo install omri --version "=1.2.9"
```

---

## Standalone CERN Zenodo Preprint DOIs (`#1 – #23`, `CC-BY-4.0`)

> **Publication Status Disclosure:** All twenty-three papers below are **self-deposited scientific preprints** (`CC-BY-4.0` manuscripts/datasets, `Apache-2.0` software); they have **not** undergone external academic journal or conference peer review.

| # | Code | Preprint DOI |
| :---: | :--- | :---: |
| **23** | `OMRI-CONSENSUS-PYRAMID-PHYSMEM` (`v1.2.9`) | [`10.5281/zenodo.25657351`](https://doi.org/10.5281/zenodo.25657351) (Concept [`10.5281/zenodo.25657350`](https://doi.org/10.5281/zenodo.25657350)) |
| **22** | `OMRI-HEAD-SYNC-VS-ADAKV (`v1.2.8`)` | [`10.5281/zenodo.25650166`](https://doi.org/10.5281/zenodo.25650166) |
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

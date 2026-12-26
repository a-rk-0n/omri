# `OMRI` (`Open LLM MRI`) v1.3.0 — Full 27-Module Mechanistic LLM MRI (`Preprints #1–#24`), `OMRI-PACKED-RAGGED-PYRREV-POWER`, `OMRI-CONSENSUS-PYRAMID-PHYSMEM`, Forensics, Auto-Slim, Transplant, Atlas, SARIF CI Gate & MCP Suite

[![CI](https://github.com/a-rk-on/omri/actions/workflows/ci.yml/badge.svg)](https://github.com/a-rk-on/omri/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/badge/PyPI-omri%3D%3D1.3.0-blue)](https://pypi.org/project/omri/1.3.0/)
[![crates.io](https://img.shields.io/badge/crates.io-omri%3D%3D1.3.0-orange)](https://crates.io/crates/omri)
[![CERN Zenodo DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25665785.svg)](https://doi.org/10.5281/zenodo.25665785)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-green.svg)](LICENSE)

> **`Science ≈ Result(Criticism) | Honesty, Reproducibility, Openness`**  
> **Website:** https://a-rk-on.github.io/#section-omri · **Concept DOI (latest):** [`10.5281/zenodo.25320884`](https://doi.org/10.5281/zenodo.25320884) · **Pinned Version DOI:** [`10.5281/zenodo.25665785`](https://doi.org/10.5281/zenodo.25665785) (`v1.3.0`)

---

## What's New in `OMRI v1.3.0` (`60` Python Modules, `27` Instrument Modules, `26` Binary CI Gates, `33/33` Canonical Tests)

- **`OMRI-PACKED-RAGGED-PYRREV-POWER` (Preprint #24 — `omri.instruments.packed_ragged_pyrrev_mri`, `--packed-ragged-pyrrev-mri`, `--packed-ragged-pyrrev-jsonl`):**
  - True flat-packed contiguous ragged KV compaction (`PackedRaggedKVCache` + Turing `sm_75`-safe `@triton.jit` ragged GQA `L=1` decode kernel, `1.000×` live FP16 K/V payload bytes + separate `+16`-tok NaN-poisoned append slack & `int32` offset metadata audit via alias-deduplicated `untyped_storage().nbytes()`, `0` `torch.cat`).
  - Exact-sum-conserving 4-variant PyramidKV causal dissection (`inv_pyramid_kv_shared_502` mirror vs. `pyramid_kv_shared_propR_502` proportional `R_l/A_l` vs. `fixA` triangulation, `sum_l K_l == 502 * L`), `SHA-256` zero-collision prompt-bank audit vs. `#22/#23`, and `100%` deployable zero-oracle `Holm(3)` (`0` oracle arms, `G_min=14`) across `22` zero-offload Colab `Tesla T4 (sm_75)` models (`1` shared `pip_freeze_sha256` archived verbatim, `22/22` in-situ `torch.profiler`).
- **Full Suite Integration:** `26` binary CI gates (`packed_ragged_pyrrev_conservation_pass`), `Diff v2` (`PACKED_RAGGED_PYRREV_DRIFT`), `HTML5 Atlas` (`#9–#24`), `OMRI-CI` (`max_inv_pyramid_vs_pyramid_dkl_nats`), `MCP` (`7` tools, `27` instruments), and `upcast_report_to_v130`.

---

## Quickstart (`pip`, `cargo` & `MCP`)

```bash
pip install "omri[scan]==1.3.0"
omri --model Qwen/Qwen2.5-3B-Instruct --dtype float16 --packed-ragged-pyrrev-mri --out mri.json --out-html atlas.html
cargo install omri --version "=1.3.0"
```

---

## Standalone CERN Zenodo Preprint DOIs (`#1 – #24`, `CC-BY-4.0`)

> **Publication Status Disclosure:** All twenty-four papers below are **self-deposited scientific preprints** (`CC-BY-4.0` manuscripts/datasets, `Apache-2.0` software); they have **not** undergone external academic journal or conference peer review.

| # | Code | Preprint DOI |
| :---: | :--- | :---: |
| **24** | `OMRI-PACKED-RAGGED-PYRREV-POWER` (`v1.3.0`) | [`10.5281/zenodo.25665814`](https://doi.org/10.5281/zenodo.25665814) (Concept [`10.5281/zenodo.25665813`](https://doi.org/10.5281/zenodo.25665813)) |
| **23** | `OMRI-CONSENSUS-PYRAMID-PHYSMEM (`v1.2.9`)` | [`10.5281/zenodo.25657351`](https://doi.org/10.5281/zenodo.25657351) |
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

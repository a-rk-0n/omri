# `OMRI` (`Open LLM MRI`) v1.3.1 — Full 28-Module Mechanistic LLM MRI (`Preprints #1–#25`), `OMRI-SPLITK-2X2PYR-ROLLOUT`, `OMRI-PACKED-RAGGED-PYRREV-POWER`, Forensics, Auto-Slim, Transplant, Atlas, SARIF CI Gate & MCP Suite

[![CI](https://github.com/a-rk-on/omri/actions/workflows/ci.yml/badge.svg)](https://github.com/a-rk-on/omri/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/badge/PyPI-omri%3D%3D1.3.1-blue)](https://pypi.org/project/omri/1.3.1/)
[![crates.io](https://img.shields.io/badge/crates.io-omri%3D%3D1.3.1-orange)](https://crates.io/crates/omri)
[![CERN Zenodo DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25673285.svg)](https://doi.org/10.5281/zenodo.25673285)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-green.svg)](LICENSE)

> **`Science ≈ Result(Criticism) | Honesty, Reproducibility, Openness`**  
> **Website:** https://a-rk-on.github.io/#section-omri · **Concept DOI (latest):** [`10.5281/zenodo.25320884`](https://doi.org/10.5281/zenodo.25320884) · **Pinned Version DOI:** [`10.5281/zenodo.25673285`](https://doi.org/10.5281/zenodo.25673285) (`v1.3.1`)

---

## What's New in `OMRI v1.3.1` (`61` Python Modules, `28` Instrument Modules, `27` Binary CI Gates, `34/34` Canonical Tests)

- **`OMRI-SPLITK-2X2PYR-ROLLOUT` (Preprint #25 — `omri.instruments.splitk_rollout_ragged_mri`, `--splitk-rollout-ragged-mri`, `--splitk-rollout-ragged-jsonl`):**
  - **`SplitKRaggedKVCache` + 3 Turing (`sm_75`)-safe `@triton.jit` kernels:** Two-stage Split-K ragged Flash-Decoding (`grid=(H_Q, NUM_SPLITS)` unnormalized `FP32` partial online-softmax → `grid=(H_Q,)` `valid_s`-guarded log-sum-exp combine), fused `O(1)`-launch scatter-append (`grid=(H_KV,)`, `1` launch/layer, `0` `.item()` D2H syncs, `0` Python head loops, `0` `torch.cat`), and 5-way alias-deduplicated `storage_audit()` (`1.000×` live FP16 payload bytes + separate slack, metadata & static `FP32` Split-K workspace).
  - **Complete `2×2` PyramidKV `(Direction × Split)` causal cube (`inv_pyramid_kv_shared_propR_502`), support-aligned `16`-step teacher-forced rollout tomography (`KL_roll16`), `SHA-256` + `13`-gram shingle prompt disjointness audit vs. `#22/#23/#24`, and rank-3 `100%` deployable zero-oracle `Holm(3)` (`0` oracle arms, `G_min=14`)** across `22` zero-offload Colab `Tesla T4 (sm_75)` models (`1` shared `pip_freeze_sha256` archived verbatim, `22/22` in-situ `torch.profiler`).
- **Full Suite Integration:** `27` binary CI gates (`splitk_rollout_ragged_conservation_pass`), `Diff v2` (`SPLITK_ROLLOUT_RAGGED_DRIFT`), `HTML5 Atlas` (`#9–#25`), `OMRI-CI` (`max_splitk_roll16_cons05_vs_adakv_dkl_nats`), `MCP` (`7` tools, `28` instruments), and `upcast_report_to_v131`.

---

## Quickstart (`pip`, `cargo` & `MCP`)

```bash
pip install "omri[scan]==1.3.1"
omri --model Qwen/Qwen2.5-3B-Instruct --dtype float16 --splitk-rollout-ragged-mri --out mri.json --out-html atlas.html
cargo install omri --version "=1.3.1"
```

---

## Standalone CERN Zenodo Preprint DOIs (`#1 – #25`, `CC-BY-4.0`)

> **Publication Status Disclosure:** All twenty-five papers below are **self-deposited scientific preprints** (`CC-BY-4.0` manuscripts/datasets, `Apache-2.0` software); they have **not** undergone external academic journal or conference peer review.

| # | Code | Preprint DOI |
| :---: | :--- | :---: |
| **25** | `OMRI-SPLITK-2X2PYR-ROLLOUT` (`v1.3.1`) | [`10.5281/zenodo.25673298`](https://doi.org/10.5281/zenodo.25673298) (Concept [`10.5281/zenodo.25673297`](https://doi.org/10.5281/zenodo.25673297)) |
| **24** | `OMRI-PACKED-RAGGED-PYRREV-POWER (`v1.3.0`)` | [`10.5281/zenodo.25665814`](https://doi.org/10.5281/zenodo.25665814) |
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

Released `2026-12-27 UTC` by **Mike Mantush** ([ORCID `0009-0004-8539-6661`](https://orcid.org/0009-0004-8539-6661)), **Arkon Research**.

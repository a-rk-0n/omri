# `OMRI` (`Open LLM MRI`) v1.3.3 — Full 30-Module Mechanistic LLM MRI (`Preprints #1–#33`), `OMRI-RAGGED-INT4-SPLITK-8K`, Forensics, Auto-Slim, Transplant, Atlas, SARIF CI Gate & MCP Suite

[![CI](https://github.com/a-rk-on/omri/actions/workflows/ci.yml/badge.svg)](https://github.com/a-rk-on/omri/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/badge/PyPI-omri%3D%3D1.3.3-blue)](https://pypi.org/project/omri/1.3.3/)
[![crates.io](https://img.shields.io/badge/crates.io-omri%3D%3D1.3.3-orange)](https://crates.io/crates/omri)
[![CERN Zenodo DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25822503.svg)](https://doi.org/10.5281/zenodo.25822503)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-green.svg)](LICENSE)

> **`Science ≈ Result(Criticism) | Honesty, Reproducibility, Openness`**  
> **Website:** https://a-rk-on.github.io/#section-omri · **Concept DOI (latest):** [`10.5281/zenodo.25320884`](https://doi.org/10.5281/zenodo.25320884) · **Pinned Version DOI:** [`10.5281/zenodo.25822503`](https://doi.org/10.5281/zenodo.25822503) (`v1.3.3`) · **Preprint #33 External Pre-Registration DOI:** [`10.5281/zenodo.25809392`](https://doi.org/10.5281/zenodo.25809392)

---

## What's New in `OMRI v1.3.3` (`64` Python Modules, `30` Instrument Modules, `29` Binary CI Gates, `36/36` Canonical Tests)

- **`OMRI-RAGGED-INT4-SPLITK-8K` (Preprint #33 — `omri.instruments.ragged_int4_splitk_mri` [frozen `d1f67206...`] + companion `omri.instruments.ragged_int4_splitk_suite`, `--ragged-int4-splitk-mri`, `--ragged-int4-splitk-jsonl`):**
  - **External Pre-Registration DOI (`10.5281/zenodo.25809392`)** published *strictly before* any `#33` LLM GPU forward pass (`prereg_timestamp_violations = 0`).
  - **Zero-materialization flat-packed ragged `uint8` `2×4-bit` INT4 (`KIVI_Q00` & `Q10`) + rolling FP16 ring tail (`RES_CAP=64`) + Turing `sm_75`-safe two-stage `@triton.jit` Split-K Flash-Decoding (`TILE_N=16` at `BLOCK_D >= 256`, `84/84` pre-DOI synthetic `T4` parity checks, `0` `tol=0` backing-byte mismatches across `24/24` checkpoints, `1` shared `pip_freeze_sha256`).**
  - **Honest Primary `Holm(3)` (`all_OK`, `G = 24`, exact `2^24` sign-flip, `C = I_3`):** `H1` E2E-16 **`1.0736×` slower** (`p_Holm = 6.437e-06`), `H2` isolated `K=8192` **`1.2874×` slower** (`p_Holm = 3.306e-04`, bimodal `MHA 6/8` faster vs `GQA 1/16`), **`H3` Equal-Byte `K=2048` `-0.3236` nats (`0/24/0` unanimous win, `p_Holm = 3.576e-07`, `IUT = True`)**.
- **Full Suite Integration:** `29` binary CI gates (`ragged_int4_splitk_conservation_pass`), `Diff v2` (`RAGGED_INT4_SPLITK_DRIFT`), `HTML5 Atlas` (`#9–#26, #33`), `OMRI-CI` (`max_ragged_int4_eqbyte_dkl_nats`), `MCP` (`7` tools, `30` instruments), and `upcast_report_to_v133`.

---

## Quickstart (`pip`, `cargo` & `MCP`)

```bash
pip install "omri[scan]==1.3.3"
omri --model Qwen/Qwen2.5-3B-Instruct --dtype float16 --ragged-int4-splitk-mri --out mri.json --out-html atlas.html
cargo install omri --version "=1.3.3"
```

---

## Standalone CERN Zenodo Preprint DOIs (`#1 – #33`, `CC-BY-4.0`)

> **Publication Status Disclosure:** All thirty-three papers below are **self-deposited scientific preprints** (`CC-BY-4.0` manuscripts/datasets, `Apache-2.0` software); they have **not** undergone external academic journal or conference peer review.

| # | Code | Preprint DOI |
| :---: | :--- | :---: |
| **33** | `OMRI-RAGGED-INT4-SPLITK-8K` (`v1.3.3`, prereg [`10.5281/zenodo.25809392`](https://doi.org/10.5281/zenodo.25809392)) | [`10.5281/zenodo.25822548`](https://doi.org/10.5281/zenodo.25822548) (Concept [`10.5281/zenodo.25822547`](https://doi.org/10.5281/zenodo.25822547)) |
| **32** | `OMRI-TF4K-BANKDISJOINT-20G (`frozen v1.3.2`)` | [`10.5281/zenodo.25775789`](https://doi.org/10.5281/zenodo.25775789) |
| **31** | `OMRI-TF4K-FREEGEN-36P (`frozen v1.3.2`)` | [`10.5281/zenodo.25755011`](https://doi.org/10.5281/zenodo.25755011) |
| **30** | `OMRI-TF4K-FRESH-LINEAGE-EXT (`frozen v1.3.2`)` | [`10.5281/zenodo.25736210`](https://doi.org/10.5281/zenodo.25736210) |
| **29** | `OMRI-TF4K-LLR-ROLLOUT (`frozen v1.3.2`)` | [`10.5281/zenodo.25730779`](https://doi.org/10.5281/zenodo.25730779) |
| **28** | `OMRI-TEMPLATE-FREE-GQA-LONGCTX (`frozen v1.3.2`)` | [`10.5281/zenodo.25714462`](https://doi.org/10.5281/zenodo.25714462) |
| **27** | `OMRI-PYR2X2-FRESH-REPLICATION (`frozen v1.3.2`)` | [`10.5281/zenodo.25703367`](https://doi.org/10.5281/zenodo.25703367) |
| **26** | `OMRI-LONGCTX-SPLITK-LAM75-CROSSOVER (`v1.3.2`)` | [`10.5281/zenodo.25680401`](https://doi.org/10.5281/zenodo.25680401) |
| **25** | `OMRI-SPLITK-2X2PYR-ROLLOUT (`v1.3.1`)` | [`10.5281/zenodo.25673298`](https://doi.org/10.5281/zenodo.25673298) |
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

Released `2026-12-31 UTC` by **Mike Mantush** ([ORCID `0009-0004-8539-6661`](https://orcid.org/0009-0004-8539-6661)), **Arkon Research**.

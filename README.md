# `OMRI` (`Open LLM MRI`) v1.3.4 — Full 31-Module Mechanistic LLM MRI (`Preprints #1–#34`), `OMRI-INT4-GQA-FUSED-8K`, Forensics, Auto-Slim, Transplant, Atlas, SARIF CI Gate & MCP Suite

[![CI](https://github.com/a-rk-on/omri/actions/workflows/ci.yml/badge.svg)](https://github.com/a-rk-on/omri/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/badge/PyPI-omri%3D%3D1.3.4-blue)](https://pypi.org/project/omri/1.3.4/)
[![crates.io](https://img.shields.io/badge/crates.io-omri%3D%3D1.3.4-orange)](https://crates.io/crates/omri)
[![CERN Zenodo DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25835076.svg)](https://doi.org/10.5281/zenodo.25835076)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-green.svg)](LICENSE)

> **`Science ≈ Result(Criticism) | Honesty, Reproducibility, Openness`**  
> **Website:** https://a-rk-on.github.io/#section-omri · **Concept DOI (latest):** [`10.5281/zenodo.25320884`](https://doi.org/10.5281/zenodo.25320884) · **Pinned Version DOI:** [`10.5281/zenodo.25835076`](https://doi.org/10.5281/zenodo.25835076) (`v1.3.4`) · **Preprint #34 External Pre-Registration DOI:** [`10.5281/zenodo.25832031`](https://doi.org/10.5281/zenodo.25832031)

---

## What's New in `OMRI v1.3.4` (`66` Python Modules, `31` Instrument Modules, `30` Binary CI Gates, `37/37` Canonical Tests)

- **`OMRI-INT4-GQA-FUSED-8K` (Preprint #34 — `omri.instruments.int4_gqa_fused_decode_mri` [pre-reg `d27e818e...`] + companion `omri.instruments.int4_gqa_fused_decode_suite`, `--int4-gqa-fused-mri`, `--int4-gqa-fused-jsonl`):**
  - Keeps frozen `#33` `ragged_int4_splitk_mri.py` (`d1f67206...`) **100% byte-identical** as the in-process `V00` control.
  - External Pre-Registration DOI (`10.5281/zenodo.25832031`) published *strictly before* any `#34` LLM GPU pass (`prereg_timestamp_violations = 0`, `42/42` synthetic `(hd, G)` cells `0` spills).
  - Coalesced `[n_blks, 16, D]` K layout + algebraically factorized `QK` + single-pass `V` + `Q_TILE<=2` GQA grouping + matched CUDA-Graph `S=32` harness across `24/24` `Tesla T4` checkpoints (`0` `tol=0` mismatches): `H1` Iso-`8K` **`0.9047×`** (`p_Holm = 3.226e-02`, borderline / `MHA`-driven; Wilcoxon concurs, `p_Bonf` & sign `p` NS), `H2` E2E-16 **`0.9543×`** (`p_Holm = 1.073e-06`), `H3` vs `#33 V00` **`0.6121×`** (`p_Holm = 8.821e-06`) — speedups vs `FP16_SplitK` depend on `K` and CUDA-Graph dispatch (eager E2E `20/24` slower, sign-flip `p=0.643` NS; iso-`K=2048` eager `23/24` slower; iso-`K=8192` eager `17/24` faster NS). Equal-Byte `K=2048` `KL_full` **`-0.3235` nats** (`ΔKL(V11−V00) = +0.000147` FP-reassoc drift, sign-flip `p=0.088` NS).
- **Full Suite Integration:** `30` binary CI gates (`int4_gqa_fused_conservation_pass`), `Diff v2` (`INT4_GQA_FUSED_DRIFT`), `HTML5 Atlas` (`#9–#26, #33, #34`), `OMRI-CI` (`max_int4_gqa_v11_over_fp16_log_lat`), `MCP` (`7` tools, `31` instruments), and `upcast_report_to_v134`.

---

## Quickstart (`pip`, `cargo` & `MCP`)

```bash
pip install "omri[scan]==1.3.4"
omri --model Qwen/Qwen2.5-3B-Instruct --dtype float16 --int4-gqa-fused-mri --out mri.json --out-html atlas.html
cargo install omri --version "=1.3.4"
```

---

## Standalone CERN Zenodo Preprint DOIs (`#1 – #34`, `CC-BY-4.0`)

> **Publication Status Disclosure:** All thirty-four papers below are **self-deposited scientific preprints** (`CC-BY-4.0` manuscripts/datasets, `Apache-2.0` software); they have **not** undergone external academic journal or conference peer review.

| # | Code | Preprint DOI |
| :---: | :--- | :---: |
| **34** | `OMRI-INT4-GQA-FUSED-8K` (`v1.3.4`, prereg [`10.5281/zenodo.25832031`](https://doi.org/10.5281/zenodo.25832031)) | [`10.5281/zenodo.25835124`](https://doi.org/10.5281/zenodo.25835124) (Concept [`10.5281/zenodo.25835123`](https://doi.org/10.5281/zenodo.25835123)) |
| **33** | `OMRI-RAGGED-INT4-SPLITK-8K (`v1.3.3`)` | [`10.5281/zenodo.25822548`](https://doi.org/10.5281/zenodo.25822548) |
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

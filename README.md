# `OMRI` (`Open LLM MRI`) v1.3.8 — Full 34-Module Mechanistic LLM MRI (`Preprints #1–#37`), `OMRI-INT4-LGC-CLOCKLOCK-CAUSAL-CROSSOVER`, Forensics, Auto-Slim, Transplant, Atlas, SARIF CI Gate & MCP Suite

[![CI](https://github.com/a-rk-on/omri/actions/workflows/ci.yml/badge.svg)](https://github.com/a-rk-on/omri/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/badge/PyPI-omri%3D%3D1.3.8-blue)](https://pypi.org/project/omri/1.3.8/)
[![crates.io](https://img.shields.io/badge/crates.io-omri%3D%3D1.3.8-orange)](https://crates.io/crates/omri)
[![CERN Zenodo DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25901299.svg)](https://doi.org/10.5281/zenodo.25901299)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-green.svg)](LICENSE)

> **`Science ≈ Result(Criticism) | Honesty, Reproducibility, Openness`**  
> **Website:** https://a-rk-on.github.io/#section-omri · **Concept DOI (latest):** [`10.5281/zenodo.25320884`](https://doi.org/10.5281/zenodo.25320884) · **Pinned Version DOI:** [`10.5281/zenodo.25901299`](https://doi.org/10.5281/zenodo.25901299) (`v1.3.8`) · **Preprint #37 External Pre-Registration v2 DOI:** [`10.5281/zenodo.25894352`](https://doi.org/10.5281/zenodo.25894352) (parent v1: [`10.5281/zenodo.25893952`](https://doi.org/10.5281/zenodo.25893952))

---

## What's New in `OMRI v1.3.8` (`69` Python Modules, `34` Instrument Modules, `33` Binary CI Gates, `40/40` Canonical Tests)

- **`OMRI-INT4-LGC-CLOCKLOCK-CAUSAL-CROSSOVER` (Preprint #37 — `omri.instruments.int4_lgc_clocklock_causal_mri` [pre-reg `e698a270...`, `"enabled": True` Day-1], `--int4-lgc-clocklock-mri`, `--int4-lgc-clocklock-jsonl`):**
  - Keeps frozen `#33` (`d1f67206...`), `#34` (`d27e818e...`), `#35` (`ce05051a...`), `#36` (`a8936ede...`), and `verify_paper36_numbers.py` (`77ade3e6...`) **100% byte-identical**.
  - Operational self-correction of `#36`'s untested `-lgc` assumption: verified `uid=0(root)` and `nvidia-smi -pm 1 / -lgc / -rgc rc=0` (`24/24` `rgc_rc == 0`). External Pre-Registration Amendment v2 (`10.5281/zenodo.25894352`, Concept `10.5281/zenodo.25894351`, parent v1 `10.5281/zenodo.25893952`) published strictly before all `24/24` fresh shards (`prereg_timestamp_violations = 0`, verifier `489ca36e...` hashed pre-DOI).
  - Counterbalanced (`12 asc / 12 desc`), `24/24` `Tesla T4` models (`16 GQA + 8 MHA`, `0` OOM, `0` spills, `0` byte mismatches, `24` unique recycled GPU UUIDs), Rank-3 `3x5` `Holm(3)` exact `2^24` sign-flip: **`H1` (`Iso K=8192` diff. SM elasticity `585->1200 MHz`) = `-0.289865`** (`p_Holm = 2.098e-04`; bimodal mixture `MHA -0.689` vs `G>=4 ~ 0`, `14`-shape borderline `p_Holm = 0.041992`), **`H2` (secant-slope diff via `900 MHz`) = `-0.057302`** (`p_Holm = 0.196281` NS), **`H3` (`E2E-16 K=2048` DiD `585->900 MHz`) = `-0.012283`** (`~1.22%`, `24/24` neg, `p_Holm = 3.576e-07`; clean `0`-bad-poll subset `n=16`: `-0.008311`, `p = 3.052e-05`).
  - Monotonic `Iso` geomean `R = T_V11 / T_FP16`: **`1.0621x -> 0.9467x -> 0.8624x`** (`4/4` `G=2` cross `1.000x`). Locked `1200 MHz` CUPTI profiler amortization: `FP16_best` fits `c_0 + c_1/n` (`R^2 = 0.9995`, `c_1 = 303.1 us`), whereas `V11_best` does not (`R^2 = 0.0475`).
- **Full Suite Integration:** `33` binary CI gates (`int4_lgc_clocklock_conservation_pass`), `Diff v2` (`INT4_LGC_CLOCKLOCK_DRIFT`), `HTML5 Atlas` (`#9–#26, #33–#37`), `OMRI-CI` (`max_lgc_clocklock_h1_diff_elast`), `MCP` (`7` tools, `34` instruments), and `upcast_report_to_v138`.

---

## Quickstart (`pip`, `cargo` & `MCP`)

```bash
pip install "omri[scan]==1.3.8"
omri --model Qwen/Qwen2.5-3B-Instruct --dtype float16 --int4-lgc-clocklock-mri --out mri.json --out-html atlas.html
cargo install omri --version "=1.3.8"
```

---

## Standalone CERN Zenodo Preprint DOIs (`#1 – #37`, `CC-BY-4.0`)

> **Publication Status Disclosure:** All thirty-seven papers below are **self-deposited scientific preprints** (`CC-BY-4.0` manuscripts/datasets, `Apache-2.0` software); they have **not** undergone external academic journal or conference peer review.

| # | Code | Preprint DOI |
| :---: | :--- | :---: |
| **37** | `OMRI-INT4-LGC-CLOCKLOCK-CAUSAL-CROSSOVER` (`v1.3.8`, prereg v2 [`10.5281/zenodo.25894352`](https://doi.org/10.5281/zenodo.25894352), v1 [`10.5281/zenodo.25893952`](https://doi.org/10.5281/zenodo.25893952)) | [`10.5281/zenodo.25901337`](https://doi.org/10.5281/zenodo.25901337) (Concept [`10.5281/zenodo.25901336`](https://doi.org/10.5281/zenodo.25901336)) |
| **36** | `OMRI-INT4-TILEN-SPLITK-FACTORIAL-AND-G2REV (`v1.3.6`/`v1.3.7`)` | [`10.5281/zenodo.25872373`](https://doi.org/10.5281/zenodo.25872373) |
| **35** | `OMRI-INT4-GQA-WARPSWEEP-AND-ORDERCTRL (`v1.3.5`)` | [`10.5281/zenodo.25854243`](https://doi.org/10.5281/zenodo.25854243) |
| **34** | `OMRI-INT4-GQA-FUSED-8K (`v1.3.4`)` | [`10.5281/zenodo.25835124`](https://doi.org/10.5281/zenodo.25835124) |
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

Released `2027-01-02 UTC` by **Mike Mantush** ([ORCID `0009-0004-8539-6661`](https://orcid.org/0009-0004-8539-6661)), **Arkon Research**.

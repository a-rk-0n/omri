# `OMRI` (`Open LLM MRI`) v1.3.6 — Full 33-Module Mechanistic LLM MRI (`Preprints #1–#36`), `OMRI-INT4-TILEN-SPLITK-FACTORIAL-AND-G2REV`, Forensics, Auto-Slim, Transplant, Atlas, SARIF CI Gate & MCP Suite

[![CI](https://github.com/a-rk-on/omri/actions/workflows/ci.yml/badge.svg)](https://github.com/a-rk-on/omri/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/badge/PyPI-omri%3D%3D1.3.6-blue)](https://pypi.org/project/omri/1.3.6/)
[![crates.io](https://img.shields.io/badge/crates.io-omri%3D%3D1.3.6-orange)](https://crates.io/crates/omri)
[![CERN Zenodo DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25872323.svg)](https://doi.org/10.5281/zenodo.25872323)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-green.svg)](LICENSE)

> **`Science ≈ Result(Criticism) | Honesty, Reproducibility, Openness`**  
> **Website:** https://a-rk-on.github.io/#section-omri · **Concept DOI (latest):** [`10.5281/zenodo.25320884`](https://doi.org/10.5281/zenodo.25320884) · **Pinned Version DOI:** [`10.5281/zenodo.25872323`](https://doi.org/10.5281/zenodo.25872323) (`v1.3.6`) · **Preprint #36 External Pre-Registration DOI:** [`10.5281/zenodo.25860870`](https://doi.org/10.5281/zenodo.25860870)

---

## What's New in `OMRI v1.3.6` (`68` Python Modules, `33` Instrument Modules, `32` Binary CI Gates, `39/39` Canonical Tests)

- **`OMRI-INT4-TILEN-SPLITK-FACTORIAL-AND-G2REV` (Preprint #36 — `omri.instruments.int4_tilen_splitk_g2rev_mri` [pre-reg `a8936ede...`], `--int4-tilen-splitk-mri`, `--int4-tilen-splitk-jsonl`):**
  - Keeps frozen `#33` (`d1f67206...`), `#34` (`d27e818e...`), and `#35` (`ce05051a...`) **100% byte-identical**.
  - External Pre-Registration DOI (`10.5281/zenodo.25860870`) published strictly before any `#36` LLM GPU pass (`prereg_timestamp_violations = 0`; verifier `verify_paper36_numbers.py` [`77ade3e6...`] and 444-record census script archived pre-DOI!).
  - Common both-arm `0`-spill `TILE_N in {16,32} x S in {16,32} x nw in {2,4,8}` factorial (`24/24` `Tesla T4` models, `0` OOMs, `0` confirmatory spills, `24` unique GPU UUIDs): **`H1` (`TN=16/32`) = `1.2800×`** (`p_Holm = 3.576e-07`), **`H2` (`S=16/32`) = `1.0826×`** (`p_Holm = 3.576e-07`), **`H3` (`V11_best / FP16_best`) = `0.8559×`** (`p_Holm = 0.065286` NS; exploratory strata: `GQA = 1.0951×` vs `MHA = 0.5228×`, confounded with `head_dim` & lineage).
  - Controlled `Block B` warm-state timing audit eliminates the `#35` directional disagreement on all 4 `g=2` sentinels (`0.7400×` slope, `0.7333×` leaf sum, `4/4` faster; all-24: `0.8166×`/`0.8036×`) while disclosing `pleias` `FP16_p33` gap outlier (`44.019 us`), `danube3` `R^2` min (`0.940807`), `FP16` profiler event overhead (`2.137x`), and `0x04` SwPowerCap (causal attribution remains unresolved without `-lgc` clock locking).
- **Full Suite Integration:** `32` binary CI gates (`int4_tilen_splitk_conservation_pass`), `Diff v2` (`INT4_TILEN_SPLITK_DRIFT`), `HTML5 Atlas` (`#9–#26, #33, #34, #35, #36`), `OMRI-CI` (`max_tilen_splitk_h3_iso8k_log_lat`), `MCP` (`7` tools, `33` instruments), and `upcast_report_to_v136`.

---

## Quickstart (`pip`, `cargo` & `MCP`)

```bash
pip install "omri[scan]==1.3.6"
omri --model Qwen/Qwen2.5-3B-Instruct --dtype float16 --int4-tilen-splitk-mri --out mri.json --out-html atlas.html
cargo install omri --version "=1.3.6"
```

---

## Standalone CERN Zenodo Preprint DOIs (`#1 – #36`, `CC-BY-4.0`)

> **Publication Status Disclosure:** All thirty-six papers below are **self-deposited scientific preprints** (`CC-BY-4.0` manuscripts/datasets, `Apache-2.0` software); they have **not** undergone external academic journal or conference peer review.

| # | Code | Preprint DOI |
| :---: | :--- | :---: |
| **36** | `OMRI-INT4-TILEN-SPLITK-FACTORIAL-AND-G2REV` (`v1.3.6`, prereg [`10.5281/zenodo.25860870`](https://doi.org/10.5281/zenodo.25860870)) | [`10.5281/zenodo.25872373`](https://doi.org/10.5281/zenodo.25872373) (Concept [`10.5281/zenodo.25872372`](https://doi.org/10.5281/zenodo.25872372)) |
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

Released `2027-01-01 UTC` by **Mike Mantush** ([ORCID `0009-0004-8539-6661`](https://orcid.org/0009-0004-8539-6661)), **Arkon Research**.

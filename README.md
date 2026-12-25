# `OMRI` (`Open LLM MRI`) v1.2.6 — Full 23-Module Mechanistic LLM MRI (`Preprints #1–#20`), `OMRI-EVICT-POLICY-X-SCRIPT`, `OMRI-SCRIPT-SALIENT-2X2`, Forensics, Auto-Slim, Transplant, Atlas, SARIF CI Gate & MCP Suite

[![CI](https://github.com/a-rk-on/omri/actions/workflows/ci.yml/badge.svg)](https://github.com/a-rk-on/omri/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/badge/PyPI-omri%3D%3D1.2.6-blue)](https://pypi.org/project/omri/1.2.6/)
[![crates.io](https://img.shields.io/badge/crates.io-omri%3D%3D1.2.6-orange)](https://crates.io/crates/omri)
[![CERN Zenodo DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25625989.svg)](https://doi.org/10.5281/zenodo.25625989)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-green.svg)](LICENSE)

> **`Science ≈ Result(Criticism) | Honesty, Reproducibility, Openness`**  
> **Website:** https://a-rk-on.github.io/#section-omri · **Concept DOI (latest):** [`10.5281/zenodo.25320884`](https://doi.org/10.5281/zenodo.25320884) · **Pinned Version DOI:** [`10.5281/zenodo.25625989`](https://doi.org/10.5281/zenodo.25625989) (`v1.2.6`)

---

## What's New in `OMRI v1.2.6` (`56` Python Modules, `23` Instrument Modules, `22` Binary CI Gates, `29/29` Canonical Tests)

- **`OMRI-EVICT-POLICY-X-SCRIPT` (Preprint #20 — `omri.instruments.evict_policy_x_script_mri`, `--evict-policy-x-script-mri`, `--evict-policy-x-script-jsonl`):**
  - Matched-budget `K=502` (`S=4, R=249, A=249`, identical `U=[4, 1287)`, uncompacted RoPE `position_ids`) eviction policy family × script-switch salience crossover across **`7` live-decoded policies** (`h2o_502`, `h2o_w32_502`, `snapkv_w32_502`, `tova_502`, `keyl2_min_502`, `keyl2_max_502`, `streaming_502` [`D_retain === 0.0` floor]) + **`4` zero-decode multi-window sweeps** (`W in {8, 64}`).
  - Exact ordered algebraic telescoping (`D(snapkv_w32 - h2o) == [D(h2o_w32 - h2o)] + [D(snapkv_w32 - h2o_w32)]`, `max |err| <= 1e-12`), window-disjoint `inside_rec` (`96` queries/model, `64 < d_rec < 249`), and prerequisite `4`-policy Hook-vs-Native `eager` audit across `20` zero-offload Colab `Tesla T4 (sm_75)` models (`1` shared `pip_freeze_sha256`, `19/19` in-situ `torch.profiler`).
- **Full Suite Integration:** `22` binary CI gates (`evict_policy_x_script_conservation_pass`), `Diff v2` (`EVICT_POLICY_SCRIPT_SENSITIVITY_DRIFT`), `HTML5 Atlas` (`#9–#20`), `OMRI-CI` (`max_evict_policy_snapkv_h2o_dret_abs`), `MCP` (`7` tools, `23` instruments), and `upcast_report_to_v126`.

---

## Quickstart (`pip`, `cargo` & `MCP`)

```bash
pip install "omri[scan]==1.2.6"
omri --model Qwen/Qwen3-4B --dtype float16 --evict-policy-x-script-mri --out mri.json --out-html atlas.html
cargo install omri --version "=1.2.6"
```

---

## Standalone CERN Zenodo Preprint DOIs (`#1 – #20`, `CC-BY-4.0`)

> **Publication Status Disclosure:** All twenty papers below are **self-deposited scientific preprints** (`CC-BY-4.0` manuscripts/datasets, `Apache-2.0` software); they have **not** undergone external academic journal or conference peer review.

| # | Code | Preprint DOI |
| :---: | :--- | :---: |
| **20** | `OMRI-EVICT-POLICY-X-SCRIPT` (`v1.2.6`) | [`10.5281/zenodo.25626007`](https://doi.org/10.5281/zenodo.25626007) (Concept [`10.5281/zenodo.25626006`](https://doi.org/10.5281/zenodo.25626006)) |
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

Released `2026-12-25 UTC` by **Mike Mantush** ([ORCID `0009-0004-8539-6661`](https://orcid.org/0009-0004-8539-6661)), **Arkon Research**.

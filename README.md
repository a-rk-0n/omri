# `OMRI` (`Open LLM MRI`) v1.2.1 — Full Mechanistic LLM MRI, `OMRI-KVCACHE-PACKED-INT4`, `EVICT-RETENTION-LOG`, `KVCACHE-CONFIRM-7B`, `KVCACHE-COMPETENT-2K`, `KVCACHE-FRACTURE`, `ABSTENTION`, `MULTITURN`, `QUANT v2`, Forensics, Auto-Slim, Transplant, Honest Atlas, SARIF CI Gate & MCP Suite

[![CI](https://github.com/a-rk-on/omri/actions/workflows/ci.yml/badge.svg)](https://github.com/a-rk-on/omri/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/badge/PyPI-omri%3D%3D1.2.1-blue)](https://pypi.org/project/omri/1.2.1/)
[![crates.io](https://img.shields.io/badge/crates.io-omri%3D%3D1.2.1-orange)](https://crates.io/crates/omri)
[![CERN Zenodo DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25572410.svg)](https://doi.org/10.5281/zenodo.25572410)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-green.svg)](LICENSE)

> **`Science ≈ Result(Criticism) | Honesty, Reproducibility, Openness`**  
> **Website:** https://a-rk-on.github.io/#section-omri · **Concept DOI (latest):** [`10.5281/zenodo.25320884`](https://doi.org/10.5281/zenodo.25320884) · **Pinned Version DOI:** [`10.5281/zenodo.25572410`](https://doi.org/10.5281/zenodo.25572410) (`v1.2.1`)

---

## What's New in `OMRI v1.2.1` (`52` Python Modules, Pure `NumPy` Core)

- **`omri.instruments.kv_packed_int4_mri` (Preprint #16: `OMRI-KVCACHE-PACKED-INT4`):**
  - **Real bit-packed `uint8` (`2 × 4-bit` nibbles/byte) `INT4` KV-cache engine** (`PackedInt4LayerState`, `pack_tensor_int4_uint8`, `unpack_tensor_int4_eager`, lazy `@triton.jit` fused `unpack_tensor_int4_triton`, `fake_qdq_from_pack_params`, rolling unquantized residual tail `r_keep`).
  - **Exact physical GPU storage & allocator accounting** (`deduplicated_storage_nbytes` via `untyped_storage().data_ptr()`, `compute_packed_int4_analytical_bytes` supporting non-divisible `head_dim=80`, verified `65/65` cells exact byte match).
  - **Native `Tesla T4 (sm_75) FP16 + SDPA` systems & quality benchmark (`17` models: `G_elig=13` primary + `3` SWA + `1` zero-KV):** clean non-tautological **`Holm(3)`** (`Bonferroni(3)` alongside, exact `2^G` sign-flip, `10k BCa` sorted by `family_id`, `G < 8` auto-downgrade).
- **Canonical Test Suite (`24/24 OK`):** adds `test_24_paper16_packed_int4_bit_exact_and_holm3` + `upcast_report_to_v121` (retaining `v120..v106` aliases).

---

## Quickstart (`pip`, `cargo`, `GitHub Action` & `MCP`)

```bash
pip install "omri[scan]==1.2.1"
omri --model Qwen/Qwen2.5-7B-Instruct --dtype float16 --evict-retention-mri --out mri.json
omri --mode check --after-json mri.json --policy examples/ci_policy_example.json --format sarif --out gate.sarif
cargo install omri --version "=1.2.1"
```

---

## CERN Zenodo DOI Registry & Standalone Self-Deposited Preprints (`#1 – #16`)

> **Publication Status Disclosure:** All sixteen papers below are **standalone self-deposited scientific preprints** on CERN Zenodo (`CC-BY-4.0` manuscripts/datasets, `Apache-2.0` software) audited by multi-model adversarial LLM Consilium rounds and reproducible binary CI gates; they have **not** undergone external academic journal or conference peer review.

| Artifact | Standalone `Preprint DOI` | Software Release DOI | Canonical Repository Files |
| :--- | :---: | :---: | :--- |
| **`OMRI` Software Suite (`v1.2.1`)** | Concept [`10.5281/zenodo.25320884`](https://doi.org/10.5281/zenodo.25320884) | [`10.5281/zenodo.25572410`](https://doi.org/10.5281/zenodo.25572410) (`v1.2.1`) | `omri/` (`52` modules) · `tests/test_omri_suite.py` (`24/24 OK`) · [`notebooks/OMRI_v1_2_1_1Click_Suite_Replication.ipynb`](notebooks/OMRI_v1_2_1_1Click_Suite_Replication.ipynb) |
| **Preprint #16 (`OMRI-KVCACHE-PACKED-INT4`)** | [`10.5281/zenodo.25575563`](https://doi.org/10.5281/zenodo.25575563) | [`10.5281/zenodo.25572410`](https://doi.org/10.5281/zenodo.25572410) (`v1.2.1`) | [`PDF`](paper/OMRI_KVCACHE_PACKED_INT4_Paper16_Real_BitPacked_Triton_INT4_and_Matched_Byte_Eviction_v1_2_1.pdf) · [`Markdown`](docs/OMRI_KVCACHE_PACKED_INT4_Paper16_Real_BitPacked_Triton_INT4_and_Matched_Byte_Eviction.md) · [`LaTeX`](paper/omri_kvcache_packed_int4.tex) |
| **Preprint #15 (`OMRI-EVICT-RETENTION-LOG`)** | [`10.5281/zenodo.25577490`](https://doi.org/10.5281/zenodo.25577490) | [`10.5281/zenodo.25550992`](https://doi.org/10.5281/zenodo.25550992) (`v1.2.0`) | [`PDF`](paper/OMRI_EVICT_RETENTION_LOG_Paper15_Causal_Buffer_Cliff_and_Long_Context_KV_Scaling_v1_2_0.pdf) · [`Markdown`](docs/OMRI_EVICT_RETENTION_LOG_Paper15_Causal_Buffer_Cliff_and_Long_Context_KV_Scaling.md) · [`LaTeX`](paper/omri_evict_retention_log_and_long_ctx.tex) |
| **Preprint #14 (`OMRI-KVCACHE-CONFIRM-7B`)** | [`10.5281/zenodo.25577345`](https://doi.org/10.5281/zenodo.25577345) | [`10.5281/zenodo.25509404`](https://doi.org/10.5281/zenodo.25509404) (`v1.1.9`) | [`PDF`](paper/OMRI_KVCACHE_CONFIRM_7B_Paper14_Confirmatory_Single_Axis_KV_and_Physical_SWA_Eviction_v1_1_9.pdf) · [`Markdown`](docs/OMRI_KVCACHE_CONFIRM_7B_Paper14_Confirmatory_Single_Axis_KV_and_Physical_SWA_Eviction.md) · [`LaTeX`](paper/omri_kvcache_confirm_7b_physical_swa_and_template_b.tex) |
| **Preprint #13 (`OMRI-KVCACHE-COMPETENT-2K`)** | [`10.5281/zenodo.25577109`](https://doi.org/10.5281/zenodo.25577109) | [`10.5281/zenodo.25487056`](https://doi.org/10.5281/zenodo.25487056) (`v1.1.8`) | [`PDF`](paper/OMRI_KVCACHE_COMPETENT_2K_Paper13_Single_Axis_KV_Factorial_and_Matched_Byte_Eviction_v1_1_8.pdf) · [`Markdown`](docs/OMRI_KVCACHE_COMPETENT_2K_Paper13_Single_Axis_KV_Factorial_and_Matched_Byte_Eviction.md) · [`LaTeX`](paper/omri_kvcache_competent_2k_single_axis_and_eviction.tex) |
| **Preprint #12 (`OMRI-KVCACHE-FRACTURE`)** | [`10.5281/zenodo.25576978`](https://doi.org/10.5281/zenodo.25576978) | [`10.5281/zenodo.25478027`](https://doi.org/10.5281/zenodo.25478027) (`v1.1.7`) | [`PDF`](paper/OMRI_KVCACHE_FRACTURE_Paper12_Live_KV_vs_Weight_Quantization_Tomography_v1_1_7.pdf) · [`Markdown`](docs/OMRI_KVCACHE_FRACTURE_Paper12_Live_KV_vs_Weight_Quantization_Tomography.md) · [`LaTeX`](paper/omri_kvcache_fracture_live_kv_vs_weight_quant.tex) |
| **Preprint #11 (`OMRI-ABSTENTION`)** | [`10.5281/zenodo.25576755`](https://doi.org/10.5281/zenodo.25576755) | [`10.5281/zenodo.25473508`](https://doi.org/10.5281/zenodo.25473508) (`v1.1.6`) | [`PDF`](paper/OMRI_ABSTENTION_Paper11_Epistemic_Self_Knowledge_and_Calibration_Tomography_v1_1_6.pdf) · [`Markdown`](docs/OMRI_ABSTENTION_Paper11_Epistemic_Self_Knowledge_and_Calibration_Tomography.md) · [`LaTeX`](paper/omri_abstention_epistemic_calibration.tex) |
| **Preprint #10 (`OMRI-MULTITURN`)** | [`10.5281/zenodo.25576734`](https://doi.org/10.5281/zenodo.25576734) | [`10.5281/zenodo.25438902`](https://doi.org/10.5281/zenodo.25438902) (`v1.1.5`) | [`PDF`](paper/OMRI_MULTITURN_Paper10_Dialogue_State_Revision_and_Stale_Echo_Tomography_v1_1_5.pdf) · [`Markdown`](docs/OMRI_MULTITURN_Paper10_Dialogue_State_Revision_and_Stale_Echo_Tomography.md) · [`LaTeX`](paper/omri_multiturn_state_revision_and_stale_echo.tex) |
| **Preprint #9 (`OMRI-QUANT v2`)** | [`10.5281/zenodo.25576668`](https://doi.org/10.5281/zenodo.25576668) | [`10.5281/zenodo.25433861`](https://doi.org/10.5281/zenodo.25433861) (`v1.1.4`) | [`PDF`](paper/OMRI_QUANT_v2_Paper9_Operator_Shapley_Real_Kernels_and_Margins_v1_1_4.pdf) · [`Markdown`](docs/OMRI_QUANT_v2_Paper9_Operator_Shapley_Real_Kernels_and_Margin_Tomography.md) · [`LaTeX`](paper/omri_quant_v2_operator_shapley_real_kernels_and_margins.tex) |
| **Preprint #8 (`OMRI-QUANT / CI`)** | [`10.5281/zenodo.25576484`](https://doi.org/10.5281/zenodo.25576484) | [`10.5281/zenodo.25387173`](https://doi.org/10.5281/zenodo.25387173) (`v1.1.1`) | [`PDF`](paper/OMRI_QUANT_Paper8_Differential_Quantization_Fracture_and_CI_Tomography_v1_1_1.pdf) · [`Markdown`](docs/OMRI_QUANT_Paper8_Differential_Quantization_Fracture_and_CI_Tomography.md) · [`LaTeX`](paper/omri_quant_differential_fracture_and_ci_tomography.tex) |
| **Preprint #7 (`OMRI-AGENT`)** | [`10.5281/zenodo.25576418`](https://doi.org/10.5281/zenodo.25576418) | [`10.5281/zenodo.25387173`](https://doi.org/10.5281/zenodo.25387173) (`v1.1.1`) | [`PDF`](paper/OMRI_AGENT_Paper7_Tool_Use_and_Injection_Hierarchy_Tomography_v1_1_1.pdf) · [`Markdown`](docs/OMRI_AGENT_Paper7_Tool_Use_and_Injection_Hierarchy_Tomography.md) · [`LaTeX`](paper/omri_agent_tool_use_injection_tomography.tex) |
| **Preprint #6 (`OMRI-COT`)** | [`10.5281/zenodo.25576324`](https://doi.org/10.5281/zenodo.25576324) | [`10.5281/zenodo.25387173`](https://doi.org/10.5281/zenodo.25387173) (`v1.1.1`) | [`PDF`](paper/OMRI_COT_Paper6_Causal_CoT_Faithfulness_Tomography_v1_1_1.pdf) · [`Markdown`](docs/OMRI_COT_Paper6_Causal_CoT_Faithfulness_Tomography.md) · [`LaTeX`](paper/omri_cot_causal_faithfulness_tomography.tex) |
| **Preprint #5 (`OMRI-RK`)** | [`10.5281/zenodo.25576230`](https://doi.org/10.5281/zenodo.25576230) | [`10.5281/zenodo.25372912`](https://doi.org/10.5281/zenodo.25372912) (`v1.1.0`) | [`PDF`](paper/OMRI_RK_Paper5_RAG_KAG_Causal_Tomography_v1_1_0.pdf) · [`Markdown`](docs/OMRI_RK_Paper5_RAG_KAG_Causal_Tomography.md) · [`LaTeX`](paper/omri_rk_rag_kag_causal_tomography.tex) |
| **Preprint #4 (`OMRI-FA`)** | [`10.5281/zenodo.25576121`](https://doi.org/10.5281/zenodo.25576121) | [`10.5281/zenodo.25372912`](https://doi.org/10.5281/zenodo.25372912) (`v1.1.0`) | [`PDF`](paper/OMRI_FA_Paper4_Scaled_2x2x2_Factorial_Ablation_Study_v1_1_0.pdf) · [`Markdown`](docs/OMRI_FA_Paper4_Scaled_2x2x2_Factorial_Ablation_Study.md) · [`LaTeX`](paper/omri_fa_scaled_factorial_ablation.tex) |
| **Preprint #3 (`OMRI-TK`)** | [`10.5281/zenodo.25575934`](https://doi.org/10.5281/zenodo.25575934) | [`10.5281/zenodo.25372912`](https://doi.org/10.5281/zenodo.25372912) (`v1.1.0`) | [`PDF`](paper/OMRI_TK_Paper3_Task_Conditioned_Memory_Kernel_v1_1_0.pdf) · [`Markdown`](docs/OMRI_TK_Paper3_Task_Conditioned_Memory_Kernel.md) · [`LaTeX`](paper/omri_tk_task_conditioned_memory_kernel.tex) |
| **Preprint #2 (`OMRI-KV`)** | [`10.5281/zenodo.25321394`](https://doi.org/10.5281/zenodo.25321394) | [`10.5281/zenodo.25320885`](https://doi.org/10.5281/zenodo.25320885) (`v1.0.5`) | [`PDF`](paper/OMRI_KV_Paper2_Live_Cache_Tomography_v1_0_5.pdf) · [`Markdown`](docs/OMRI_KV_Paper2_Live_Cache_MRI.md) · [`LaTeX`](paper/omri_kv_live_cache_tomography.tex) |
| **Preprint #1 (`Layer MRI`)** | [`10.5281/zenodo.25321036`](https://doi.org/10.5281/zenodo.25321036) | [`10.5281/zenodo.25320885`](https://doi.org/10.5281/zenodo.25320885) (`v1.0.5`) | [`PDF`](paper/OMRI_Paper1_Universal_Neural_MRI_v1_0_5.pdf) · [`Markdown`](docs/OMRI_Paper1_Layer_MRI.md) · [`LaTeX`](paper/arkon_v1_0_6_universal_neural_mri.tex) |

Released `2026-12-23 UTC` by **Mike Mantush** ([ORCID `0009-0004-8539-6661`](https://orcid.org/0009-0004-8539-6661)), **Arkon Research**.

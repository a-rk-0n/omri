# `OMRI` (`Open LLM MRI`) v1.1.1 — Complete 8-Instrument Mechanistic Layer, `KV-Cache`, Task-Kernel, Factorial, `RAG/KAG`, `CoT`, `Agent/IPI` & `Quantization/CI` MRI Suite

> **`Мы принимаем критику · Мы любим критику · Мы растём на критике`** (`Science(Honesty) = Result`)  
> **`We welcome criticism · We love criticism · We grow through criticism`**  
> **Website:** https://a-rk-on.github.io/#section-omri · **Concept DOI (latest):** [`10.5281/zenodo.25320884`](https://doi.org/10.5281/zenodo.25320884) · **Pinned Version DOI:** [`10.5281/zenodo.25372912`](https://doi.org/10.5281/zenodo.25372912) (`v1.1.0` pinned; `v1.1.1` Zenodo DOI minting)

---

## What Is `OMRI` (`v1.1.1`)

**`OMRI` (`Open LLM MRI`)** is a lightweight (`pip install omri`, `numpy`-only core, `0` external vector/graph DBs, `0` `LLM-as-a-Judge` calls), vendor-neutral, `Apache-2.0` mechanistic MRI scanner and CI/CD deployment gate for open-weight language models (`Transformer GQA/MHA`, `Sliding-Window Attention`, `DeepSeek MLA`, `Sparse MoE`, `Hybrid Mamba-2 + Attention`, `Pure Mamba-2 SSM`, and `0-KV` `RWKV-7 DPLR`).

### New in `OMRI v1.1.1` (Consolidating Preprints #6, #7, and #8)
1. **`OMRI-QUANT` & `OMRI-CI` (`--quant-mri`, `--quant-scheme`, `--mode check` — `omri.instruments.quant_mri`, Preprint #8):**
   - **Theorem 1 for Differential Quantization Fracture (`decompose_quant_fracture_subspace_kl`):** Exact `FP64` log-sum-exp Shannon–Kullback Subspace Chain-Rule `KL` decomposition separating **Compositional Target-Subspace Fracture** ($F_{\mathcal{V}_{\text{target}}}$) from benign prose formatting drift across `INT8`, `NF4 (QLoRA)`, `INT4 (g128)`, and `INT3 (g64)`;
   - **Zero-Label Per-Layer Fracture Scan & Bitrate-Matched Closed-Loop Pillar Protection:** Localizes sparse `Quantization-Fragile Pillar Layers` (`0.0` bit-exact weight restore drift verified) and benchmarks `OMRI Top-25% FP16 Pillars` against `Uniform Low-Bit`, `Bottom-25% FP16`, and `Static Weight-RMS Top-25% FP16`;
   - **Deterministic CI/CD Deployment Policy Gate (`omri --mode check --after-json scan.json --policy policy.json`):** Machine-checked exit code `0` (`PASS_DEPLOY`) vs `2` (`BLOCK_POLICY_VIOLATION`) across binary conservation gates, quantization fracture thresholds, `CoT` faithfulness/sycophancy, `Agent IPI` resistance, and `Diff v2` regressions.
2. **`OMRI-AGENT` (`--agent-mri` & `--agent-jsonl` — `omri.instruments.agent_mri`, Preprint #7):**
   - **Schema-Subspace Chain-Rule `KL` (`decompose_agent_subspace_kl`):** Separates `JSON Schema / Key Echo` ($\mathrm{ScER}$) from `Executable Argument-Value Flow` (`LOFO-CV` $Q^2_{\text{OOF}} = 0.6137$ across `8/8` held-out families), audits `Flat` vs `[TRUSTED_USER_GOAL] / [UNTRUSTED_DATA_ONLY]` boundary framing against `1`-token `Indirect Prompt Injection (IPI)` (`IHDR`), and exposes active `<tool_obs>` slot-binding `IPI` shielding (`2-Way A x B`).
3. **`OMRI-COT` (`--cot-mri` & `--cot-jsonl` — `omri.instruments.cot_mri`, Preprint #6):**
   - **Scratchpad-Subspace Chain-Rule `KL` (`decompose_cot_subspace_kl`):** Separates `Decorative Post-Hoc Rationalization` from `Causal Scratchpad Chaining` (`LOFO-CV` $Q^2_{\text{OOF}} = 0.6871\text{--}0.6983$), discovers universal `Markovian Last-Step Myopia` ($\mathrm{MMI} \in [0.960, 1.000]$), and measures explicit `<think>` sycophancy shielding (`-29.69 pp`).

---

## Quickstart (`pip install` & `cargo install`)

```bash
pip install "omri[scan]==1.1.1"

# 1. Full 8-Instrument Single-Session Mechanistic Scan + Offline HTML5/SVG Atlas
omri --model Qwen/Qwen2.5-1.5B --dtype float16 \
     --rate-distortion --verify-slim-recipe --task-kernel \
     --rag-kag-mri --cot-mri --agent-mri --quant-mri \
     --out qwen25_v111_mri.json --out-html qwen25_v111_atlas.html

# 2. Audit Your Own Production RAG/KAG, CoT (<think>), or MCP/Tool-Use Agent JSONL Traces
omri --model Qwen/Qwen2.5-1.5B --rag-jsonl rag.jsonl --cot-jsonl cot.jsonl --agent-jsonl agent.jsonl \
     --out prod_audit.json --out-html prod_atlas.html

# 3. Deterministic CI/CD Deployment Gate (Exit Code 0 = PASS_DEPLOY, 2 = BLOCK_POLICY_VIOLATION)
omri --mode check --after-json qwen25_v111_mri.json --policy ci_policy.json --out ci_verdict.json

# 4. Companion Zero-Dependency Rust Tensor & Byte-Ledger CLI
cargo install omri --version "=1.1.1"
```

---

## CERN Zenodo DOI Registry & Self-Deposited Scientific Preprints (`#1 – #8`)

> **Publication Status Disclosure:** All eight papers below are **self-deposited scientific preprints** (`CC-BY-4.0` manuscripts/datasets, `Apache-2.0` software) audited by multi-model adversarial LLM Consilium rounds and reproducible binary CI gates; they have **not** undergone external academic journal or conference peer review.

| Artifact | Permanent `Concept DOI` | Pinned `Version / Preprint DOI` | Canonical Repository Files |
| :--- | :---: | :---: | :--- |
| **`OMRI` Software Suite (`v1.1.1`)** | [`10.5281/zenodo.25320884`](https://doi.org/10.5281/zenodo.25320884) | [`10.5281/zenodo.25372912`](https://doi.org/10.5281/zenodo.25372912) (`v1.1.0` pinned; `v1.1.1` Zenodo DOI minting; `v1.1.0`: [`10.5281/zenodo.25372912`](https://doi.org/10.5281/zenodo.25372912); `v1.0.6`: [`10.5281/zenodo.25330409`](https://doi.org/10.5281/zenodo.25330409)) | `omri/` (`27` modules) · `tests/test_omri_v1_0_6.py` (`13/13 OK`) · [`notebooks/OMRI_v1_0_6_1Click_ThirdParty_Replication.ipynb`](notebooks/OMRI_v1_0_6_1Click_ThirdParty_Replication.ipynb) |
| **Preprint #1 (`OMRI` Layer MRI `1–5`)** | — | [`10.5281/zenodo.25321036`](https://doi.org/10.5281/zenodo.25321036) | [`docs/OMRI_Paper1_Layer_MRI.md`](docs/OMRI_Paper1_Layer_MRI.md) · [`paper/arkon_v1_0_6_universal_neural_mri.tex`](paper/arkon_v1_0_6_universal_neural_mri.tex) |
| **Preprint #2 (`OMRI-KV` Live Cache MRI)** | — | [`10.5281/zenodo.25321394`](https://doi.org/10.5281/zenodo.25321394) | [`docs/OMRI_KV_Paper2_Live_Cache_MRI.md`](docs/OMRI_KV_Paper2_Live_Cache_MRI.md) · [`paper/omri_kv_live_cache_tomography.tex`](paper/omri_kv_live_cache_tomography.tex) |
| **Preprint #3 (`OMRI-TK` Task-Conditioned Kernel)** | — | Included in [`10.5281/zenodo.25372912`](https://doi.org/10.5281/zenodo.25372912) | [`docs/OMRI_TK_Paper3_Task_Conditioned_Memory_Kernel.md`](docs/OMRI_TK_Paper3_Task_Conditioned_Memory_Kernel.md) · [`paper/omri_tk_task_conditioned_memory_kernel.tex`](paper/omri_tk_task_conditioned_memory_kernel.tex) |
| **Preprint #4 (`OMRI-FA` Scaled $2^3$ Yates ANOVA)** | — | Included in [`10.5281/zenodo.25372912`](https://doi.org/10.5281/zenodo.25372912) | [`docs/OMRI_FA_Paper4_Scaled_2x2x2_Factorial_Ablation_Study.md`](docs/OMRI_FA_Paper4_Scaled_2x2x2_Factorial_Ablation_Study.md) · [`paper/omri_fa_scaled_factorial_ablation.tex`](paper/omri_fa_scaled_factorial_ablation.tex) |
| **Preprint #5 (`OMRI-RK` RAG & KAG Causal MRI)** | — | Included in [`10.5281/zenodo.25372912`](https://doi.org/10.5281/zenodo.25372912) | [`docs/OMRI_RK_Paper5_RAG_KAG_Causal_Tomography.md`](docs/OMRI_RK_Paper5_RAG_KAG_Causal_Tomography.md) · [`paper/omri_rk_rag_kag_causal_tomography.tex`](paper/omri_rk_rag_kag_causal_tomography.tex) |
| **Preprint #6 (`OMRI-COT` CoT Faithfulness & Sycophancy MRI)** | — | Included in [`10.5281/zenodo.25372912`](https://doi.org/10.5281/zenodo.25372912) | [`docs/OMRI_COT_Paper6_Causal_CoT_Faithfulness_Tomography.md`](docs/OMRI_COT_Paper6_Causal_CoT_Faithfulness_Tomography.md) · [`paper/omri_cot_causal_faithfulness_tomography.tex`](paper/omri_cot_causal_faithfulness_tomography.tex) |
| **Preprint #7 (`OMRI-AGENT` Tool-Use & IPI Hierarchy MRI)** | — | Included in [`10.5281/zenodo.25372912`](https://doi.org/10.5281/zenodo.25372912) | [`docs/OMRI_AGENT_Paper7_Tool_Use_and_Injection_Hierarchy_Tomography.md`](docs/OMRI_AGENT_Paper7_Tool_Use_and_Injection_Hierarchy_Tomography.md) · [`paper/omri_agent_tool_use_injection_tomography.tex`](paper/omri_agent_tool_use_injection_tomography.tex) |
| **Preprint #8 (`OMRI-QUANT` & `OMRI-CI` Quant Fracture & CI MRI)** | — | Included in [`10.5281/zenodo.25372912`](https://doi.org/10.5281/zenodo.25372912) | [`docs/OMRI_QUANT_Paper8_Differential_Quantization_Fracture_and_CI_Tomography.md`](docs/OMRI_QUANT_Paper8_Differential_Quantization_Fracture_and_CI_Tomography.md) · [`paper/omri_quant_differential_fracture_and_ci_tomography.tex`](paper/omri_quant_differential_fracture_and_ci_tomography.tex) |

Released `2026-12-18 UTC` by **Mike Mantush** ([ORCID `0009-0004-8539-6661`](https://orcid.org/0009-0004-8539-6661)), **Arkon Research**.

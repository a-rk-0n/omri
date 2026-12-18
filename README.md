# `OMRI` (`Open LLM MRI`) v1.1.0 — Unified Layer, Live `KV-Cache`, Task-Kernel, Factorial & `RAG/KAG` Causal MRI Suite

> **`Мы принимаем критику · Мы любим критику · Мы растём на критике`** (`Science(Honesty) = Result`)  
> **`We welcome criticism · We love criticism · We grow through criticism`**  
> **Website:** https://a-rk-on.github.io/#section-omri · **Concept DOI (latest):** [`10.5281/zenodo.25320884`](https://doi.org/10.5281/zenodo.25320884) · **Pinned Version DOI:** [`10.5281/zenodo.25330409`](https://doi.org/10.5281/zenodo.25330409) (`v1.0.6` pinned; `v1.1.0` Zenodo DOI minting)

---

## What Is `OMRI` (`v1.1.0`)

**`OMRI` (`Open LLM MRI`)** is a lightweight (`pip install omri`, `numpy`-only core, `0` external vector/graph DBs, `0` `LLM-as-a-Judge` calls), vendor-neutral, `Apache-2.0` mechanistic MRI scanner for open-weight language models (`Transformer GQA/MHA`, `Sliding-Window Attention`, `DeepSeek MLA`, `Sparse MoE`, `Hybrid Mamba-2 + Attention`, `Pure Mamba-2 SSM`, and `0-KV` `RWKV-7 DPLR`).

### New in `OMRI v1.1.0` (Consolidating Preprints #3, #4, and #5)
1. **`OMRI-RK` (`--rag-kag-mri` & `--rag-jsonl` — `omri.instruments.rag_kag_mri`):**
   - **Theorem 1 (`decompose_multihop_subspace_kl`):** Exact `FP64` Shannon–Kullback Subspace Chain-Rule `KL` decomposition separating **Hop-1 Bridge-Echo Leakage** from **2-Hop Target Compositional Flow** (`LOFO-CV` $Q^2_{\text{OOF}} = 0.6605\text{--}0.6930$ across 8 unseen architecture families);
   - **`RAG` Positional & `Stale-Consensus Override` MRI:** Quantifies `Lost-in-the-Middle` (`LMI`), `Recency Skew`, zero-context-verified world-prior compliance, and multi-chunk `Stale-Consensus` hijacking (`70.31%` cohort error when `3` superseded chunks outvote `1` authoritative update);
   - **Bring-Your-Own-Chunks Production Trace Auditor (`--rag-jsonl traces.jsonl`):** Audits real retrieved `RAG` chunks or `KAG` subgraphs via exact `Hamming == 1` ($\Delta T = 0$) single-token perturbations without any `LLM-as-a-Judge` API.
2. **`OMRI-FA` (`omri.instruments.factorial_anova`):** Exact orthogonal $2^3$ Yates Factorial ANOVA (machine-precision Parseval & $R_{\text{int}}$ identities, closed-form Abramowitz–Stegun Student-$t$, exact $2^G$ sign-flip & `Holm-Bonferroni` FWER control, and `0`-parameter-discrepancy `Sparse-MoE vs Dense` capacity decomposition).
3. **`OMRI-TK` (`--task-kernel` — `omri.instruments.task_kernel`):** Non-ceiling `M`-key task-conditioned causal memory kernel $K_{\text{task}}(\Delta \mid q, M)$ + chance-anchored Hill `LOFO-CV` transfer law (`Q^2_OOF = 0.8093–0.8935`).
4. **Zero-Padding `L_min` Batched Forward Accelerator (`ModelSession.forward_prompts_last_logits_lmin`):** Bit-exact zero-pad equal-length and `L_min` shared-prefix batching across `--task-kernel`, `--rag-kag-mri`, and `--rag-jsonl`, plus new offline `HTML5/SVG` Atlas panels (`--out-html`) and `Diff v2` (`--mode diff`) `KAG` / `Stale-Consensus` regression detectors.

---

## Quickstart (`pip install` & `cargo install`)

```bash
pip install "omri[scan]==1.1.0"

# 1. Unified Single-Session Layer + Live KV-Cache + Task-Kernel + RAG/KAG Subspace MRI + Offline HTML5/SVG Atlas
omri --model Qwen/Qwen2.5-1.5B --dtype float16 \
     --rate-distortion --verify-slim-recipe --task-kernel --rag-kag-mri \
     --out qwen25_v110_mri.json --out-html qwen25_v110_atlas.html

# 2. Audit Your Own Production RAG / GraphRAG Traces (Zero LLM-as-a-Judge, Exact Hamming-1 Counterfactual KL)
omri --model Qwen/Qwen2.5-1.5B --rag-jsonl my_rag_traces.jsonl \
     --out prod_rag_audit.json --out-html prod_rag_atlas.html

# 3. Forensic Differential Regression Check (Base vs Quantized / Fine-Tuned)
omri --mode diff --before-json base_mri.json --after-json quant_mri.json --out diff_report.json

# 4. Companion Zero-Dependency Rust Tensor & Byte-Ledger CLI
cargo install omri --version "=1.1.0"
```

---

## CERN Zenodo DOI Registry & Self-Deposited Scientific Preprints (`#1 – #5`)

> **Publication Status Disclosure:** All five papers below are **self-deposited scientific preprints** (`CC-BY-4.0` manuscripts/datasets, `Apache-2.0` software) audited by multi-model adversarial LLM Consilium rounds and reproducible binary CI gates; they have **not** undergone external academic journal or conference peer review.

| Artifact | Permanent `Concept DOI` | Pinned `Version / Preprint DOI` | Canonical Repository Files |
| :--- | :---: | :---: | :--- |
| **`OMRI` Software Suite (`v1.1.0`)** | [`10.5281/zenodo.25320884`](https://doi.org/10.5281/zenodo.25320884) | [`10.5281/zenodo.25330409`](https://doi.org/10.5281/zenodo.25330409) (`v1.0.6` pinned; `v1.1.0` Zenodo DOI minting; `v1.0.6`: [`10.5281/zenodo.25330409`](https://doi.org/10.5281/zenodo.25330409)) | `omri/` (`24` modules) · `tests/test_omri_v1_0_6.py` (`10/10 OK`) · [`notebooks/OMRI_v1_0_6_1Click_ThirdParty_Replication.ipynb`](notebooks/OMRI_v1_0_6_1Click_ThirdParty_Replication.ipynb) |
| **Preprint #1 (`OMRI` Layer MRI `1–5`)** | — | [`10.5281/zenodo.25321036`](https://doi.org/10.5281/zenodo.25321036) | [`docs/OMRI_Paper1_Layer_MRI.md`](docs/OMRI_Paper1_Layer_MRI.md) · [`paper/arkon_v1_0_6_universal_neural_mri.tex`](paper/arkon_v1_0_6_universal_neural_mri.tex) |
| **Preprint #2 (`OMRI-KV` Live Cache MRI)** | — | [`10.5281/zenodo.25321394`](https://doi.org/10.5281/zenodo.25321394) | [`docs/OMRI_KV_Paper2_Live_Cache_MRI.md`](docs/OMRI_KV_Paper2_Live_Cache_MRI.md) · [`paper/omri_kv_live_cache_tomography.tex`](paper/omri_kv_live_cache_tomography.tex) |
| **Preprint #3 (`OMRI-TK` Task-Conditioned Kernel)** | — | Included in [`10.5281/zenodo.25330409`](https://doi.org/10.5281/zenodo.25330409) | [`docs/OMRI_TK_Paper3_Task_Conditioned_Memory_Kernel.md`](docs/OMRI_TK_Paper3_Task_Conditioned_Memory_Kernel.md) · [`paper/omri_tk_task_conditioned_memory_kernel.tex`](paper/omri_tk_task_conditioned_memory_kernel.tex) |
| **Preprint #4 (`OMRI-FA` Scaled $2^3$ Yates ANOVA)** | — | Included in [`10.5281/zenodo.25330409`](https://doi.org/10.5281/zenodo.25330409) | [`docs/OMRI_FA_Paper4_Scaled_2x2x2_Factorial_Ablation_Study.md`](docs/OMRI_FA_Paper4_Scaled_2x2x2_Factorial_Ablation_Study.md) · [`paper/omri_fa_scaled_factorial_ablation.tex`](paper/omri_fa_scaled_factorial_ablation.tex) |
| **Preprint #5 (`OMRI-RK` RAG & KAG Causal MRI)** | — | Included in [`10.5281/zenodo.25330409`](https://doi.org/10.5281/zenodo.25330409) | [`docs/OMRI_RK_Paper5_RAG_KAG_Causal_Tomography.md`](docs/OMRI_RK_Paper5_RAG_KAG_Causal_Tomography.md) · [`paper/omri_rk_rag_kag_causal_tomography.tex`](paper/omri_rk_rag_kag_causal_tomography.tex) |

Released `2026-12-18 UTC` by **Mike Mantush** ([ORCID `0009-0004-8539-6661`](https://orcid.org/0009-0004-8539-6661)), **Arkon Research**.

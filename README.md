# OMRI (`Open LLM MRI`) — Open-Source Unified Layer (`Levels 1–5`) & Live KV-Cache (`Levels KV-0..KV-3`) Neural MRI Suite (`v1.0.5` · CERN Zenodo DOI: [`10.5281/zenodo.25320885`](https://doi.org/10.5281/zenodo.25320885))

> **`Мы принимаем критику · Мы любим критику · Мы растём на критике` (`Science(Honesty) = Result`)**  
> **`We welcome criticism · We love criticism · We grow through criticism`**

**`OMRI` (`Open LLM MRI`)** is a vendor-neutral, open-source (`Apache-2.0`) five-level byte-level and causal mechanistic scanner for open-weight language models — spanning dense `GQA` Transformers, Sliding-Window Attention (`SWA`), Multi-Head Latent Attention (`MLA`), Sparse `MoE`, Selective State-Space Models (`Mamba` / `Mamba-2`), hybrid SSM-Attention architectures, and matrix-recurrent `RWKV-7` networks.

- **Website:** https://a-rk-on.github.io *(mirror: https://a-rk-0n.github.io)*
- **Source Repositories:** https://github.com/a-rk-on/omri · https://gitlab.com/a-rk-on/omri *(parent ecosystem: https://github.com/a-rk-on/arkon)*
- **Python Scanner (`PyPI`):** `pip install omri` *(alias: `pip install open-llm-mri`)*
- **Zero-Dependency Rust Tensor & Byte-Ledger Inspector (`crates.io`):** `cargo install omri`

---

## Five-Level Neural MRI Protocol (`omri.scanner`)

1. **Level 1 — Exact Byte Ledger & Unquantized `FP32` Spectral Ranks:** Computes parameter byte distributions alongside Stable Rank ($r_{\text{st}} = \sum_i \sigma_i^2 / \sigma_1^2$), Entropic Rank ($r_{\text{ent}} = \exp(-\sum_i p_i \ln p_i)$), and Participation Ratio across every sequence-mixer and channel-mixer matrix.
2. **Level 2 — Counterfactual Memory Kernel $K_{\text{KL}}(\Delta)$ & Gradient Horizon:** Measures live causal span-patching divergence across token lags $\Delta \in [1, 4608]$ against empirical floating-point noise floors.
3. **Level 3 — Exact-Norm Raw Lens & Ridge-Regularized Affine Tuned Lens:** Evaluates layerwise prediction trajectories while respecting architecture-specific `RMSNorm` / `LayerNorm`, `QK-Norm`, logit scaling, and softcapping.
4. **Level 4 — Manifold-Preserving `Resample` vs `Zero` Causal Knockouts & `Hydra` Self-Repair:** Separates genuine causal layer routing from off-manifold norm shock with `1,000`-bootstrap `95%` confidence intervals and Benjamini–Hochberg `FDR` ($q < 0.01$).
5. **Level 5 — Exact Structural vs Contribution Sparsity & Sufficient Continuation-State Audits:** Measures `ReLU^2` vs `SwiGLU` channel-mixer sparsity and cross-step continuation-state sufficiency (`WKV`, `Token-Shift`, `Conv1D`, `SWA`, `KV-cache`).

---

## Quickstart

### Python Five-Level Causal Scanner
```bash
pip install omri
# Scan any HuggingFace CausalLM pinned by revision SHA:
omri --arch hf --model Qwen/Qwen2.5-3B --dtype float16 --n-probes 320 --out-json qwen25_mri.json

# Scan a native RWKV-7 (.pth) checkpoint with full DPLR operator audit:
omri --arch rwkv7_pth --model rwkv7-g1d-0.1b-20260129-ctx8192.pth --vocab rwkv_vocab_v20230424.txt --out-json rwkv7_mri.json
```

### Rust Zero-Crate Tensor Header & Byte-Ledger Inspector (`crates.io/crates/omri`)
```bash
cargo install omri
omri --self-test
omri inspect model.safetensors
```

## License & Attribution
Licensed under **Apache-2.0**. Created by **Mike Mantush** ([ORCID `0009-0004-8539-6661`](https://orcid.org/0009-0004-8539-6661)) and **Arkon Research** (`https://a-rk-on.github.io`).

---

## Live `KV-Cache` Tomography (`OMRI-KV` Levels `KV-0..KV-3`) & Canonical Papers (`v1.0.5`)

- **Paper #1 (`OMRI` Levels 1–5, `9.61 / 10 Freeze Ready`):** [`docs/16_Arkon_v1_0_6_Universal_Neural_MRI_Paper.md`](docs/16_Arkon_v1_0_6_Universal_Neural_MRI_Paper.md) · PDF: [`paper/OMRI_Paper1_Universal_Neural_MRI_v1_0_5.pdf`](paper/OMRI_Paper1_Universal_Neural_MRI_v1_0_5.pdf) · CERN Zenodo Preprint DOI: [`10.5281/zenodo.25321036`](https://doi.org/10.5281/zenodo.25321036)
- **Paper #2 (`OMRI-KV` Levels KV-0..KV-3, `9.69 / 10 Freeze Ready`):** [`docs/18_OMRI_KV_Live_Cache_Tomography_Paper.md`](docs/18_OMRI_KV_Live_Cache_Tomography_Paper.md) · PDF: [`paper/OMRI_KV_Paper2_Live_Cache_Tomography_v1_0_5.pdf`](paper/OMRI_KV_Paper2_Live_Cache_Tomography_v1_0_5.pdf) · CERN Zenodo Preprint DOI: [`10.5281/zenodo.25321394`](https://doi.org/10.5281/zenodo.25321394)

```bash
pip install "omri[scan]==1.0.5"
omri-kv --model Qwen/Qwen2.5-3B --dtype float16 --out qwen25_kv_mri.json
omri-unified --model Qwen/Qwen2.5-3B --dtype float16 --out qwen25_2in1_mri.json
```

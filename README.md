# `OMRI` (`Open LLM MRI`) v1.0.6 — Unified 2-in-1 Layer & Live `KV-Cache` Mechanistic MRI Suite

> **`Мы принимаем критику · Мы любим критику · Мы растём на критике`** (`Science(Honesty) = Result`)  
> **`We welcome criticism · We love criticism · We grow through criticism`**  
> **Website:** https://a-rk-on.github.io/#omri · **Concept DOI (latest):** [`10.5281/zenodo.25320884`](https://doi.org/10.5281/zenodo.25320884) · **Pinned Version DOI:** [`10.5281/zenodo.25320885`](https://doi.org/10.5281/zenodo.25320885) (`v1.0.5` pinned; `v1.0.6` Zenodo webhook queued)

---

## 🔬 Что такое `OMRI` простыми словами («Мотор» vs «МРТ-сканер»)

**`OMRI` (`Open LLM MRI` — Открытый МРТ для больших языковых моделей)** — это не отдельная программа для общения в чате, а **диагностический «сканер» или «рентген» для нейросетей**. Если **`Arkon`** — это «мотор», который запускает модель локально на вашем устройстве, то **`OMRI`** — это диагностический инструмент (микроскоп), который позволяет заглянуть внутрь любого мотора (`Transformer`, `GQA`, `SWA`, `MLA`, `MoE`, `Mamba-2`, `RWKV-7`) и измерить по байтам, как именно он работает:

- **Как модель хранит информацию:** распределение байтов и 3 спектральных ранга (`FP64`) в матрицах весов на каждом слое.
- **Насколько далеко в прошлое она реально помнит контекст:** каузальное ядро памяти `K_KL(Δ)` и непотолочное целевое ядро `K_task(Δ | q)` (`--task-kernel`) над измеренным шумовым полом.
- **Как принимаются решения на каждом этаже:** кросс-валидированные траектории `Affine Tuned Lens` и переключение концептов между 4 языками (`EN / RU / ZH / DE`).
- **Какие части модели действительно важны:** причинностные нокауты слоёв, самовосстановление конвейера (`Hydra`) и специализация экспертов `Sparse MoE` (`--mla-moe`).
- **Живая томография `KV`-кэша и безопасное сжатие:** налог «стояночного тормоза» первого токена, 32-шаговая «зомби-память», выпуск бесплатных инференс-патчей `--emit-kivi-config` (`b_K` и `γ`), Лагранжев Парето-аллокатор `--rate-distortion` со строгой `Split-Conformal` гарантией `--verify-slim-recipe`, детектор «тихой лоботомии длинного контекста» `--mode diff` и автономный офлайн `HTML5/SVG` МРТ-Атлас `--out-html` (`0` внешних CDN).

---

## Quickstart (`pip install` & `cargo install`)

```bash
pip install "omri==1.0.6"

# 1. Full 2-in-1 Single-Session Scan + Deployable KIVI Patch + Pareto Allocator + Conformal Certificate + Offline HTML Atlas + Raw NPZ Sidecar
omri --model Qwen/Qwen2.5-3B --dtype float16 \
     --emit-kivi-config qwen25_kivi_patch.json \
     --rate-distortion --verify-slim-recipe --task-kernel \
     --out qwen25_mri.json --out-npz qwen25_probes.npz --out-html qwen25_atlas.html

# 2. NF4 4-bit Single-Session Scan (unquantized BF16/FP16->FP32 safetensors SVD + live NF4 KV tomography)
omri --model Qwen/Qwen2.5-3B --dtype nf4_fp16 --out qwen25_nf4_mri.json

# 3. Forensic Pre/Post Diff v2 (Silent Long-Context Lobotomy Detector)
omri --mode diff --before-json qwen25_mri.json --after-json qwen25_nf4_mri.json --out diff_fp16_vs_nf4.json

# 4. Companion Zero-Dependency Rust CLI
cargo install omri --version "=1.0.6"
```

---

## CERN Zenodo DOI Registry & Self-Deposited Scientific Preprints

> **Publication Status Disclosure:** Both papers below are **self-deposited scientific preprints on CERN Zenodo** that passed 4 rounds of automated cross-LLM Consilium audit and reproducible binary CI gate checks; they have **not** been peer-reviewed by an academic journal or conference. Empirical tables in both preprints reflect the frozen `v1.0.5` snapshot (`tools/repro_v1_0_5/`), while `omri v1.0.6` ships the upgraded modular scanner suite.

| Artifact | Permanent `Concept DOI` | Pinned `Version / Preprint DOI` | Files |
| :--- | :---: | :---: | :--- |
| **`OMRI` Software Suite** | [`10.5281/zenodo.25320884`](https://doi.org/10.5281/zenodo.25320884) | [`10.5281/zenodo.25320885`](https://doi.org/10.5281/zenodo.25320885) (`v1.0.5` pinned; `v1.0.6` Zenodo webhook queued) | Modular `omri/` Python package + Rust CLI + `tools/repro_v1_0_5/` |
| **Preprint #1 (`OMRI` Levels `1–5`)** | — | [`10.5281/zenodo.25321036`](https://doi.org/10.5281/zenodo.25321036) | [`docs/OMRI_Paper1_Layer_MRI.md`](docs/OMRI_Paper1_Layer_MRI.md) · [`paper/OMRI_Paper1_Universal_Neural_MRI_v1_0_5.pdf`](paper/OMRI_Paper1_Universal_Neural_MRI_v1_0_5.pdf) |
| **Preprint #2 (`OMRI-KV` Levels `KV-0..KV-3`)** | — | [`10.5281/zenodo.25321394`](https://doi.org/10.5281/zenodo.25321394) | [`docs/OMRI_KV_Paper2_Live_Cache_MRI.md`](docs/OMRI_KV_Paper2_Live_Cache_MRI.md) · [`paper/OMRI_KV_Paper2_Live_Cache_Tomography_v1_0_5.pdf`](paper/OMRI_KV_Paper2_Live_Cache_Tomography_v1_0_5.pdf) |

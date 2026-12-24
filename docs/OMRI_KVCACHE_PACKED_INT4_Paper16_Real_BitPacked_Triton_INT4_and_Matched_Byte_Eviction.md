# OMRI Preprint #16 (`OMRI-KVCACHE-PACKED-INT4`): Memory–Latency Trade-Offs of Real Bit-Packed `uint8` + Triton `INT4` KV-Cache Compression and Matched-Byte Eviction on Native `FP16` `Tesla T4 (sm_75)`

> **TL;DR (Non-Acceleration Notice):** This method **slows decode latency on `13/13` primary models** on `Tesla T4 (sm_75)` (`Triton_stream` vs pre-allocated `FP16_static`). Pooled `H1`/`H3` averages mix heterogeneous hardware, PyTorch/Triton builds, and model sizes (`7/13` `2×T4 GQA` models display a `SDPBackend.MATH`-consistent latency/memory signature; actual Kaggle SDPA dispatch was not profiled in situ) and are **not directly transferable** to non-fallback deployments.

**Author:** Mike Mantush (ORCID: [`0009-0004-8539-6661`](https://orcid.org/0009-0004-8539-6661)), Arkon Research  
**Software Suite:** `OMRI (Open LLM MRI) v1.2.1` (`52` Python modules, `Apache-2.0`; dataset/manuscript `CC-BY-4.0`)  
**Concept DOI (latest):** [`10.5281/zenodo.25320884`](https://doi.org/10.5281/zenodo.25320884) (previous `v1.2.0`: [`10.5281/zenodo.25550992`](https://doi.org/10.5281/zenodo.25550992))  
**Motto:** *`Science ≈ Result(Criticism) | Honesty, Reproducibility, Openness`*

> **Publication Status & Pre-Registration Disclosure:** This document is a **self-deposited scientific preprint** archived on CERN Zenodo. It has **not** undergone external academic journal or conference peer review; automated multi-model LLM Consilium audits check arithmetic, internal consistency, and methodological framing, but do not independently certify raw GPU traces or constitute peer review. Protocol `OMRI_PAPER16_KVCACHE_PACKED_INT4_V121` (`prespec SHA-256: 159406b00b47d1bb...`) was locked **locally** before target-model GPU execution and is **not** registered on an external third-party registry (e.g., OSF). Post-load deviation disclosed honestly: `LGAI-EXAONE/EXAONE-3.5-7.8B-Instruct` required `trust_remote_code=True` in `transformers 5.20.2` and was excluded under the pre-declared rule without altering the locked prespec file. Systems `bs=4, T=4096` cells use chunked prefill (`q_chunk=256`, preventing artificial `4–8 GiB` `math`-SDPA FP32 prefill OOMs on `sm_75`) and benchmark `Triton_stream` against a **pre-allocated contiguous `FP16` static buffer (`_PreallocFP16Cache`, zero `torch.cat` per step)** rather than only default HuggingFace `DynamicCache.cat` (reported alongside outside `Holm(3)`).

---

## Abstract

Prior mechanistic KV-cache tomography preprints (`#12–#15`) measured **fake-QDQ** (software-emulated quantize–dequantize without packing bits) `INT4` quantization in **emulated `BF16`** on `Tesla T4 (sm_75)` GPUs, omitting allocator decomposition and decode latency. This study evaluates the **memory–latency trade-off** of a **real bit-packed `uint8` (`2 × 4-bit` nibbles/byte)** `INT4` KV-cache engine (`omri.instruments.kv_packed_int4_mri.PackedInt4LayerState`) with a lazy `@triton.jit` fused unpack kernel and single-layer reusable workspace across **`17` open-weight models** (`13` primary full-KV `GQA/MHA` lineages with **`G=13` eligible**, all `13/13` primary `fp16_finite_ok=YES`; `3` SWA controls including `gemma3_swa` `NO†` non-finite FP16; and `1` zero-KV `mamba2-2.7b-hf` control) in **native `FP16 + SDPA`** on `Tesla T4 (sm_75)` (`9×` dual-GPU `2×T4` + `4×` single-GPU `1×T4` systems runs under unified `transformers 5.20.2` and `triton 3.6.0/3.8.0`). No complete native `FP16` reference cache is intentionally retained alongside the packed cache during primary decode measurements; `FP16` residual tails and transient per-layer reconstruction workspaces are included in all reported peaks. Across **`65/65`** non-OOM `(model, config)` cells (`8×5 + 5×4 = 60` primary + SWA: `gemma2_swa`=1, `starcoder2_swa`=2, `gemma3_swa`=2), deduplicated GPU `untyped_storage().nbytes()` matches analytical payload equations to the exact byte. Under the clean pre-declared **`Holm(3)`** family (`α = 0.05`, `Bonferroni(3)` alongside, zero manipulation checks inside Holm; confirmatory tier: **`CONFIRMATORY_GE8`**; note pooled `H1`/`H3` combine heterogeneous hardware/runtime strata where `7/13` `2×T4 GQA` runs exhibit larger baseline overheads and ratios closer to unity consistent with a `SDPBackend.MATH` fallback — backend-specific attenuation remains unverified in situ, see §2.1 — and `llama31`/`mistral` share identical KV shapes so the effective independent sample size may be below `13` and is unestimated):
- **`H1` (Sum of Per-Device Peak Allocation Deltas Log-Ratio, `T=4096, bs=4`):** mean **`-0.593436`** (**pooled, composition-dependent geometric-mean ratio `exp(mean) = 0.552×`**, i.e., **`1.81×` smaller / `44.8%` lower**; persistent storage itself compresses **`3.15×`** on divisible `d` and **`2.87×`** on `d=80`), median **`-0.457155`** (**median ratio `exp(median) = 0.633×`**), `13/13` reductions (`0` increases), `p_raw=0.000244`, **`p_Holm(3)=0.000732`**, `p_Bonf(3)=0.000732`.
- **`H2` (Quality at Matched Persistent Bytes, `KL(PackedInt4_KIVI) − KL(H2O_FP16)`, `T=4096, bs=1`):** mean **`-0.037217`** nats, median **`-0.000070`** nats (`7/13` favoring KIVI, `6/13` favoring H2O), `p_raw=0.612549`, **`p_Holm(3)=0.612549`**, `p_Bonf(3)=1.000000`. **Insufficient evidence of a systematic difference; equivalence was not tested**, and the mean is sensitive to `phi4` (`gate=0.0%`, `-0.524044` nats; dropping `phi4` reverses the mean sign to `+0.003352`).
- **`H3` (Batched 32-Step Decode Latency Log-Ratio, `Triton_stream / FP16_static`, `T=4096, bs=4`, `10` warmup + `15` counterbalanced repeats):** per-regime slowdown ranges **`1.05–1.21×`** (`2×T4 GQA`, `n=7`), **`1.83–2.19×`** (`1×T4 GQA`, `n=3`), and **`3.97–8.97×`** (`MHA kvh=32`, `n=3`; full range `1.05–8.97×`); pooled, composition-dependent mean **`0.624171`** (**`exp(mean) = 1.867×`**), median **`0.188655`** (**`exp(median) = 1.208×`**, median lineage = `falcon3`), `13/13` slower than native `FP16_static`, `p_raw=0.000244`, **`p_Holm(3)=0.000732`**, `p_Bonf(3)=0.000732`.

We observe **only slowdowns (zero speedup)** relative to native `FP16` on `sm_75`: Triton layer-streaming beats eager unpacking (`geom-mean 1.78×` faster, descriptive secondary) yet is slower than both pre-allocated `FP16_static` (`1.867×` geometric mean / `1.208×` median) and default `DynamicCache.cat` (`1.507×` geometric mean / `1.146×` median).

---

## 1. Experimental Protocol, Hardware Baseline & Anti-Strawman Controls

- **Native `sm_75` Precision, Unified `transformers 5.20.2`, & Platform Split:** All evaluations run in **`float16`** (native `Tesla T4` Tensor Cores; avoiding `BF16` software emulation) under unified **`transformers 5.20.2`** with PyTorch `sdpa` (except `gemma-2-9b-it`, using `eager` due to `attn_logit_softcapping = 50.0`). `FlashAttention-2` is unavailable on `sm_75`. Quality (`H2`), competence gates, SWA controls, and `mamba2` ran on Kaggle `2×T4` (`triton 3.6.0`). For the leak-free systems pass (`bs=4, T=4096`, `q_chunk=256`, bounded-residual assertions; pass: `v4_leak_free`), `9` dual-GPU `2×T4` models ran on Kaggle (`triton 3.6.0`, exact Kaggle `torch` version not persisted in shard JSON; `max_memory={0: "8.5GiB", 1: "10.5GiB"}`) and `4` single-GPU `1×T4` models ran on Colab `T4` (`torch 2.14.1+cu130`, `triton 3.8.0`). Thus `1×T4` vs `2×T4` confounds hardware count, model size (`3B–4B` vs `7B–9B`), provider, PyTorch build, and `Triton` minor version (`3.8.0` vs `3.6.0`).
- **Anti-Strawman Static Buffer Baseline (`_PreallocFP16Cache`):** Because default HuggingFace `DynamicCache` executes `torch.cat` on every decode step (observed `1.76–1.81×` slower on large `MHA` caches), our primary `H1`/`H3` baseline is a **pre-allocated contiguous `FP16` static buffer** (`fp16_static`, zero `torch.cat` per step). Default `DynamicCache.cat` (`fp16_dyn`) is reported alongside outside `Holm(3)`.
- **Single-Arm Isolation, Residual Bounds & Allocator Hygiene:** `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` is set identically across arms; `empty_cache()` and `torch.cuda.synchronize(gi)` across all used GPUs run strictly between arms/runs and never inside timed decode loops. After isolated chunked `FP16` prefill (`del kw, ts, insp, dc_p`), KV tensors are snapshotted to CPU RAM so no complete native `FP16` reference cache is intentionally retained alongside `PackedInt4` during primary decode measurements (rolling `FP16` residual tails and transient single-layer reconstruction buffers *are* included in measured peaks; `full_unpack_ablation` intentionally materializes all layers separately). Host-to-device transfers occur prior to `torch.cuda.synchronize` + `time.perf_counter()`. Hard runtime assertions enforce bounded residuals: post-prefill residual `<= 128 MiB` (enforced at runtime, **not persisted to JSON**) and `|steady_pack_only − pers_pk| <= 128 MiB` (persisted as `Leak Δ` in Table 1b: **`10.0–84.0 MiB`**). Note `<= 128 MiB` establishes a tolerance bound rather than mathematically zero leakage. An earlier `v3` prototype retained `kw["past_key_values"]` and was discarded and rerun cleanly as `v4`. Note also that `expandable_segments:True` typically drives `inactive_split_bytes` to `0.0 MiB`, and **zero inactive-split bytes does not imply zero fragmentation** (compare `Tri res-slack % = (res − (W_alloc + alloc_Δ))/res`, a reserved-slack proxy rather than isolated fragmentation, in Table 1b). Note on `2×T4`: `H1` compares the **sum of per-device independent peak allocation deltas** (which may exceed the simultaneous aggregate peak if `GPU0` and `GPU1` peak at different instants) rather than isolated KV storage.
- **Real Bit-Packed `uint8` Engine (`PackedInt4LayerState`) & Exact Quantization Equations:** Stores `2 × 4-bit` asymmetric nibbles per byte (`lo | (hi << 4)`), native `FP16` `(scale, x_min)` per group of `g=32` computed in `FP32`:
  - `x_f = fp32(x_group)`, `x_min = min(x_f)`, `rng = max(max(x_f) − x_min, 1e-8)` (FP32)
  - `scale_16 = fp16(rng / 15.0)`, `x_min_16 = fp16(x_min)`
  - `q = clamp(round((x_f − fp32(x_min_16)) / max(fp32(scale_16), 1e-12)), 0, 15)` (stored as `uint8` nibble)
  - Dequant: `y = fp16(fp32(q) · fp32(scale_16) + fp32(x_min_16))`. (Note: the `1e-8` `rng` floor underflows `FP16` when `rng / 15 < 6e-8` — groups with range `≲ 9e-7` yield subnormal or zero `scale_16`; zero `scale_16` is safely clamped to `1e-12` in `FP32`, giving `q = 0` and exact `y = x_min_16`, avoiding `[0, 15]` `zero_point` clamping bias on DC-shifted activations.)
  For one attention layer with batch `B`, `h_kv` KV heads, head dim `d`, sequence length `L`, `fp_elem_bytes = 2`, residual threshold `r = 32`:
  - **`t_quant = g · max(0, floor((L − r) / g))`**, **`r_keep = L − t_quant`** (e.g. `L=31 → t_quant=0, r_keep=31`; `L=4096 → t_quant=4064, r_keep=32`).
  - `K` (`per_channel`, grouped along `t_quant`): `n_gK = t_quant / g`; payload + meta = `B · h_kv · d · n_gK · (g/2 + 2·2)` bytes.
  - `V` (`per_token`, grouped along `d` with trailing zero-padding when `d mod g != 0`): `n_gV = ceil(d / g)`; payload + meta = `B · h_kv · t_quant · n_gV · (g/2 + 2·2)` bytes.
  - Unquantized residual tail: `2 · B · h_kv · r_keep · d · 2` bytes.
  - Thus for divisible `d ∈ {96, 128, 256}` at `L=4096`: `packed / native = (4064/4096)·(0.5 + 4/32)/2 + 32/4096 = 0.317871` (**`3.146×`**). For `stablelm3` (`d=80 → n_gV = 3`, padded to `96`, `V` padded by `96/80 = 1.2×`): `packed / native = (4064/4096)·((0.5 + 4/32) + 1.2·(0.5 + 4/32))/4 + 32/4096 = 0.348877` (**`2.866×`**, Table 1a rounds to `2.87×`), and when `head_dim` is not a multiple of `32`, the `V`-tensor is unpacked eagerly (`triton_used_k=True, triton_used_v=False`).
  - Deduplication keys on `untyped_storage().data_ptr()` (`data_ptr()` as deduplication key, `nbytes()` as storage size; CUDA UVA assigns distinct pointers across GPUs). All **`65/65`** non-OOM cells (`8×5 + 5×4 = 60` primary + SWA: `gemma2_swa`=1, `starcoder2_swa`=2, `gemma3_swa`=2; enumerated individually in `exact_storage_manifest` inside empirical JSON) verify **packed KV backing storage** (not materialized `H2O` score/index buffers). `WS 1L` in Table 1a reports **aggregate** 1-layer workspace across used GPUs (1 layer per GPU on `2×T4`).
- **Bitwise Parity Separation (Extended `torch.equal` vs End-to-End Logit Parity):** We separate two checks:
  1. **CUDA/Triton unpack tensor bit-identity:** Pre-flight startup assertions on every GPU verify `hd=128` (`12/12` in `omri_v1_2_1_t4_verification_report.json`); additionally, an extended Colab `T4` suite (`omri_v1_2_1_extended_parity_t4.json`, `SHA-256: 0a42388fe7a5176ebb7bafe6907436ba1b793c922699c0c399f0e6e33c953fb4`, `torch 2.14.1+cu130`, `triton 3.8.0`) verifies **`48/48`** flush-boundary cases across **`head_dim ∈ {80, 96, 128, 256}`** (`L ∈ {31, 32, 33, 4095, 4096, 4097}`, `KIVI_Q00` & `Q10`, including `hd=80` `K` Triton vs eager and `V` eager fallback) plus **`4/4`** extreme-value cases (`constant 3.25`, `all zeros` with `max_abs_err == 0.0`, and `±50.0` DC-shifted Gaussians), all **`torch.equal(view(uint16)) == True`** (Triton vs eager tensor bit-identity) and `exact_byte_match == True`.
  2. **End-to-end packed-vs-fake-QDQ logit parity** (Tables 3 & 6): checked across **`15/15`** `fp16_finite_ok=YES` models (`13` primary + `gemma2_swa` + `starcoder2_swa`; excluding `gemma3_swa` `NO†` non-finite FP16 logits and `mamba2` zero-KV), achieving exact FP32 `max|z_pk − z_fk| == 0.0` in JSON (printed to 4 d.p. as `0.0000`) and `top1_match_all=True` on all `15/15` finite models.
- **Honest Byte-Matched `H2O` Persistent-Budget Accounting (`H2`):** On `T=4096, bs=1` (pure `Template A`, `Hamming=1, dL=0`, `16` balanced pairs = `32` queries, disjoint from the `24`-pair = `48`-query competence gate `Gate %`, full-vocab `FP64 KL(P_fp16 || Q_arm)`), our `Q`-blocked `H2O` scorer (`h2o_50`: `4` sink tokens + half recent / half attention-heavy) charges **one layer-shared `FP32` cumulative attention score vector** (`4 · L` B) and **one layer-shared `int32` retained index vector** (`4 · k_keep` B). For `bpt = 2 · h_kv · d · 2` bytes/token, `k_keep` is the largest integer `<= L` satisfying **`k_keep · bpt + 4 · L + 4 · k_keep <= packed_layer_bytes`** (floor `k_keep >= 8`). Note this matches **persistent retained storage**, not peak memory (temporary `Q`-blocked scoring buffers during prefill are excluded). *Per-head caveat:* if a deployment maintained **per-head** `H2O` scores instead of layer-shared scores, metadata cost would jump `h_kv×` (`4 · h_kv · L`), shrinking `k_keep` further (Table 3b). `Streaming_matched` (`sink=4`, rest recent, `0` score/index overhead) and `Q10` (`per_token K, per_token V`) are evaluated identically.
- **Timing Protocol, Repeat Order & `Eager (n=5)` Justification:** Reported latencies in Table 2 are **batched decode-step latency (`ms/step = total 32-step decode wall-clock ms / 32` at `B=4`)**, *not* amortized time per generated token across 4 sequences. Host `perf_counter()` is bracketed by `torch.cuda.synchronize` on all used GPUs. Clocks are *not* software-locked; `nvidia-smi` temp/clocks/power are logged before and after timing (raw JSON), though two boundary snapshots cannot guarantee steady clocks throughout timed loops. Primary arms run `10` warmups + **`15` counterbalanced crossover repeats** for `Static`/`Triton` (even `ri`: `Static → Triton → Dynamic`; odd `ri`: `Triton → Static → Dynamic`; `Dynamic` always runs third, retaining mild order/drift sensitivity). Anti-baseline `Eager_stream` executes **`n=5` post-warmup repeats** (`ri=0..4`, potential thermal/clock drift confound relative to `ri=0..14`) solely to limit GPU session runtime given **`1.14–2.96×`** slower eager unpacking (`1.14–1.53×` on `2×T4 GQA`, `1.49×` on `1×T4 stablelm3`, `2.24–2.96×` on `1×T4 GQA`/`2×T4 MHA`); `Eager` does not enter `Holm(3)`.
- **Pre-Declared Exclusions & Statistical Reproducibility Parameters:** Excluded prior to GPU runs: `openbmb/MiniCPM4-8B` (`trust_remote_code=True`), `openbmb/MiniCPM3-4B` (MLA + remote code), `deepseek-ai/DeepSeek-V2-Lite-Chat` (MLA + ~32 GB weights), `CohereForAI/aya-expanse-8b` (gated HTTP 401). Post-load exclusion: `EXAONE-3.5-7.8B-Instruct` (`trust_remote_code=True` under `transformers 5.20.2`). Non-eligible primary models: `[]`. Statistical params (`NumPy 2.5.4`): `BCa` uses a fresh `np.random.default_rng(20261230)` (PCG64) per call, `10,000` resamples, vectors sorted ascending by `family_id`, `prop_lt` clamped to `[1/(B+1), 1−1/(B+1)]`, delete-1 jackknife acceleration, Acklam rational inverse-normal (`~1e-9`), `np.quantile` linear interpolation; exact `2^G` sign-flip (`tol = 1e-15` on mean in primary `Holm(3)`, `1e-12 · max(1, sum|x|)` on sum in secondary); exact Wilcoxon signed-rank (`w_stat = min(W+, W−)`, zero/tie `tol = 1e-15`, tail `tol = 1e-12`).
- **Artifact Provenance (64-hex SHA-256):** `prespec=159406b00b47d1bb02b63167cec3aae469415cf2f09516345c8b99ce86664dc5`, `design_consilium=7ab4e9c5e972d2d7e91348e493b97dd40de7d361ec9129cf8ae9747ef15fa6b9`, `empirical=1882caf40d7165a54c4315a3d8dbbd8c5c3c89f53551df0738bbe6d0a7094725`, `sensitivity=301f882490e42f72096b6cf3d88ff746d29d8dbcfe745c7bb55362d06d53aa1d`, `ext_parity_t4=0a42388fe7a5176ebb7bafe6907436ba1b793c922699c0c399f0e6e33c953fb4`, `omri_bundle=2990336680cb42648899a099556e02c4c631051351bd44a80f9119733a4080bc` (`52` modules listed in `omri_module_manifest` inside empirical JSON).

---

## 2. Primary Systems, 4-Way Allocator Decomposition & Latency Results (`bs=4, T=4096`)

### Table 1a. Physical Storage Verification & Peak Compression (`bs=4, T=4096, n_dec=32`)

| Lineage (`model_id`) | Tier / Attn (`h_kv`, `d`, `n_lay`) | `FP16` finite | Gate `%` (`k/n`) | Native Pers (GiB) | Packed Pers (GiB) | Exact Cells | Stor. `×` | `FP16_static` Peak `Δ` (GiB) | Packed Tri Peak `Δ` (GiB) | Peak `×` | Full-Unpack Peak (GiB) | WS 1L (MiB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `deepseek_mha` (`deepseek-ai/deepseek-llm-7b-chat`) | 2xT4 / MHA_kvh32 (32,128,30) | YES | 2.1 (1/48) | 7.500 | 2.384 | `4/4` | 3.15× | 7.886 | 3.520 | 2.24× | 8.733 | 516.0 |
| `falcon3` (`tiiuae/Falcon3-7B-Instruct`) | 2xT4 / GQA_le8 (4,256,28) | YES | 100.0 (48/48) | 1.750 | 0.556 | `5/5` | 3.15× | 3.233 | 2.165 | 1.49× | 3.273 | 129.0 |
| `glm4` (`zai-org/GLM-4-9B-0414`) | 2xT4 / GQA_le8 (2,128,40) | YES | 100.0 (48/48) | 0.625 | 0.199 | `5/5` | 3.15× | 2.278 | 1.883 | 1.21× | 2.278 | 32.2 |
| `granite3_kv` (`ibm-granite/granite-3.1-8b-instruct`) | 2xT4 / GQA_le8 (8,128,40) | YES | 83.3 (40/48) | 2.500 | 0.795 | `5/5` | 3.15× | 4.307 | 2.727 | 1.58× | 4.338 | 129.0 |
| `llama31` (`unsloth/Meta-Llama-3.1-8B-Instruct`) | 2xT4 / GQA_le8 (8,128,32) | YES | 91.7 (44/48) | 2.000 | 0.636 | `5/5` | 3.15× | 3.803 | 2.564 | 1.48× | 3.838 | 129.0 |
| `mistral` (`unsloth/mistral-7b-instruct-v0.3`) | 2xT4 / GQA_le8 (8,128,32) | YES | 29.2 (14/48) | 2.000 | 0.636 | `5/5` | 3.15× | 3.803 | 2.564 | 1.48× | 3.838 | 129.0 |
| `nemotron4` (`nvidia/Nemotron-Mini-4B-Instruct`) | 1xT4 / GQA_le8 (8,128,32) | YES | 68.8 (33/48) | 2.000 | 0.636 | `4/4` | 3.15× | 2.098 | 0.827 | 2.54× | 2.195 | 64.5 |
| `olmo2` (`allenai/OLMo-2-1124-7B-Instruct`) | 2xT4 / MHA_kvh32 (32,128,32) | YES | 72.9 (35/48) | 8.000 | 2.543 | `4/4` | 3.15× | 8.390 | 3.683 | 2.28× | 9.233 | 516.0 |
| `phi4` (`microsoft/Phi-4-mini-instruct`) | 1xT4 / GQA_le8 (8,128,32) | YES | 0.0 (0/48) | 2.000 | 0.636 | `5/5` | 3.15× | 2.066 | 0.796 | 2.60× | 2.164 | 64.5 |
| `qwen3` (`Qwen/Qwen3-8B`) | 2xT4 / GQA_le8 (8,128,36) | YES | 95.8 (46/48) | 2.250 | 0.715 | `5/5` | 3.15× | 4.055 | 2.645 | 1.53× | 4.088 | 129.0 |
| `smollm3` (`HuggingFaceTB/SmolLM3-3B`) | 1xT4 / GQA_le8 (4,128,36) | YES | 66.7 (32/48) | 1.125 | 0.358 | `5/5` | 3.15× | 1.190 | 0.470 | 2.53× | 1.238 | 32.2 |
| `stablelm3` (`stabilityai/stablelm-zephyr-3b`) | 1xT4 / MHA_kvh32 (32,80,32) | YES | 35.4 (17/48) | 5.000 | 1.744 | `4/4` | 2.87× | 5.171 | 2.718 | 1.90× | 5.833 | 161.2 |
| `yi15` (`01-ai/Yi-1.5-9B-Chat`) | 2xT4 / GQA_le8 (4,128,48) | YES | 95.8 (46/48) | 1.500 | 0.477 | `4/4` | 3.15× | 3.164 | 2.203 | 1.44× | 3.172 | 64.5 |

*Note: `n_lay` = transformer layer count (distinct from sequence length `L`). `Gate %` = `k_updated / 48` accuracy on the disjoint native-`FP16` `Template A` competence gate (`T=4096`). Although `phi4` (`0.0%`) and `deepseek_mha` (`2.1%`) fail task competence (validity threat for `H2`, §2.1 & Table 5), `H1`/`H3` are physical systems metrics independent of task accuracy. `Exact Cells` = exact `untyped_storage().nbytes() == analytical_bytes` count per model (`8×5 + 5×4 = 60` primary + `5` SWA = `65/65`). `EXAONE-3.5-7.8B-Instruct` excluded post-load (`trust_remote_code=True`).*

### Table 1b. Complete 4-Way GPU Allocator Decomposition, Weight-Residency & Leak Audit (`bs=4, T=4096`)

| Lineage | `sum(W_alloc)` / `2·N` (`GB`) | `Stat` alloc `Δ` (GiB) | `Stat` peak `Δ` (GiB) | `Stat` res. (GiB) | `Stat` inact (MiB) | `Stat` `GPU0/1` pk | `Tri` steady+WS (GiB) | `Tri` peak `Δ` (GiB) | `Tri` res. (GiB) | `Tri` res-slack `%` | `Tri` inact (MiB) | `Tri` `GPU0/1` pk | Leak `Δ` (MiB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `deepseek_mha` | 13.888/13.821 | 7.636 | 7.886 | 20.945 | 0.0 | `3.904/3.982` | 2.966 | 3.520 | 16.594 | 4.1% | 0.0 | `1.721/1.799` | 79.5 |
| `falcon3` | 14.978/14.911 | 1.846 | 3.233 | 17.238 | 0.0 | `1.607/1.626` | 0.764 | 2.165 | 16.129 | 8.7% | 0.0 | `1.073/1.092` | 84.0 |
| `glm4` | 18.868/18.801 | 0.699 | 2.278 | 19.834 | 0.0 | `1.074/1.205` | 0.300 | 1.883 | 19.414 | 7.9% | 0.0 | `0.919/0.964` | 71.1 |
| `granite3_kv` | 16.409/16.342 | 2.539 | 4.307 | 19.617 | 0.0 | `2.081/2.226` | 0.940 | 2.727 | 18.041 | 10.0% | 0.0 | `1.333/1.393` | 20.0 |
| `llama31` | 16.094/16.061 | 2.035 | 3.803 | 18.877 | 0.0 | `1.892/1.911` | 0.781 | 2.564 | 17.609 | 10.4% | 0.0 | `1.272/1.292` | 20.0 |
| `mistral` | 14.563/14.496 | 2.035 | 3.803 | 17.455 | 0.0 | `1.892/1.911` | 0.781 | 2.564 | 16.168 | 11.2% | 0.0 | `1.272/1.292` | 20.0 |
| `nemotron4` | 8.415/8.381 | 2.066 | 2.098 | 9.930 | 0.0 | `2.098` | 0.749 | 0.827 | 8.641 | 0.6% | 0.0 | `0.827` | 52.0 |
| `olmo2` | 14.597/14.597 | 8.140 | 8.390 | 22.176 | 0.0 | `4.156/4.234` | 3.125 | 3.683 | 17.498 | 4.3% | 0.0 | `1.803/1.880` | 79.5 |
| `phi4` | 7.672/7.672 | 2.035 | 2.066 | 9.266 | 0.0 | `2.066` | 0.718 | 0.796 | 7.998 | 1.6% | 0.0 | `0.796` | 20.0 |
| `qwen3` | 16.381/16.381 | 2.287 | 4.055 | 19.402 | 0.0 | `1.955/2.100` | 0.861 | 2.645 | 18.002 | 10.4% | 0.0 | `1.293/1.353` | 20.0 |
| `smollm3` | 6.184/6.150 | 1.175 | 1.190 | 6.941 | 0.0 | `1.190` | 0.430 | 0.470 | 6.207 | 0.2% | 0.0 | `0.470` | 42.0 |
| `stablelm3` | 5.624/5.591 | 5.092 | 5.171 | 10.510 | 0.0 | `5.171` | 1.955 | 2.718 | 8.162 | 11.7% | 0.0 | `2.718` | 54.7 |
| `yi15` | 17.726/17.659 | 1.522 | 3.164 | 19.715 | 0.0 | `1.546/1.618` | 0.550 | 2.203 | 18.740 | 9.0% | 0.0 | `1.086/1.116` | 10.0 |

*Note: Units differ intentionally: `sum(W_alloc)` / `2·N` are decimal **`GB`** (`10^9 B`, total weights-only allocated bytes vs `2 × total_parameters`); KV/allocator columns are binary **`GiB`** (`2^30 B`) or **`MiB`** (`2^20 B`). `Tri res-slack % = (Tri_res − (W_alloc + Tri_alloc_Δ)) / Tri_res`, computed from exact **integer bytes** on comparable absolute bases (a reserved-slack proxy, not pure fragmentation). Worked example (`deepseek_mha`): `(17,817,403,392 − (13,887,841,280 + 3,203,925,504)) / 17,817,403,392 = 4.07%` (rounded to `4.1%`). `inact = inactive_split_bytes.all.current` (`0.0 MiB` under `expandable_segments:True`; **zero inactive-split ≠ zero fragmentation**). `Leak Δ = |steady_post_pack_only − pk_persistent_b|` (absolute MiB, all `13/13` in `10.0–84.0 MiB <= 128 MiB`). `GPU0/1 pk` shows per-device independent peak allocation deltas summed for Table 1a (for `glm4`, `full_unpack_peak = 2,445,965,312 B` vs `FP16_static peak Δ = 2,446,422,016 B` — diff `-456,704 B`, confirmed distinct allocations in raw JSON).*

### Table 2. Synchronized Batched Decode-Step Latency (`ms/step = decode32/32`, `B=4, T=4096`, `10` Warmup + `15` Interleaved Repeats)

| Lineage | `Triton` ver | `tri_k/v` | `FP16_static` med (IQR) ms/step | `FP16_dyn` med ms/step | `Triton` med (IQR) ms/step | `Tri/Static` `×` | `Tri/Dyn` `×` | `Eager (n=5)` med (IQR) | `Eag/Tri` `×` | `H3 ln(Tri/Stat)` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `deepseek_mha` | `3.6.0` | `T/T` | 92.86 (0.12) | 165.10 | 380.84 (1.10) | 4.101× | 2.307× | 1121.62 (0.16) | 2.945× | 1.4113 |
| `falcon3` | `3.6.0` | `T/T` | 281.31 (0.18) | 296.38 | 339.71 (0.16) | 1.208× | 1.146× | 519.71 (0.73) | 1.530× | 0.1887 |
| `glm4` | `3.6.0` | `T/T` | 442.71 (0.20) | 447.47 | 464.53 (0.21) | 1.049× | 1.038× | 530.54 (0.17) | 1.142× | 0.0481 |
| `granite3_kv` | `3.6.0` | `T/T` | 462.52 (0.05) | 483.76 | 545.34 (0.15) | 1.179× | 1.127× | 802.12 (0.16) | 1.471× | 0.1647 |
| `llama31` | `3.6.0` | `T/T` | 378.93 (0.10) | 395.86 | 445.43 (0.22) | 1.175× | 1.125× | 650.78 (0.11) | 1.461× | 0.1617 |
| `mistral` | `3.6.0` | `T/T` | 377.35 (0.14) | 393.90 | 446.29 (0.29) | 1.183× | 1.133× | 651.97 (0.17) | 1.461× | 0.1678 |
| `nemotron4` | `3.8.0` | `T/T` | 58.84 (1.71) | 76.92 | 129.11 (3.73) | 2.194× | 1.679× | 325.91 (1.16) | 2.524× | 0.7859 |
| `olmo2` | `3.6.0` | `T/T` | 101.86 (0.04) | 179.26 | 404.14 (1.13) | 3.967× | 2.255× | 1196.18 (0.75) | 2.960× | 1.3781 |
| `phi4` | `3.8.0` | `T/T` | 65.28 (0.19) | 91.74 | 138.46 (0.54) | 2.121× | 1.509× | 336.91 (0.46) | 2.433× | 0.7519 |
| `qwen3` | `3.6.0` | `T/T` | 421.10 (0.15) | 440.06 | 496.18 (0.14) | 1.178× | 1.127× | 727.10 (0.15) | 1.465× | 0.1641 |
| `smollm3` | `3.8.0` | `T/T` | 49.36 (0.47) | 58.87 | 90.49 (0.58) | 1.833× | 1.537× | 203.02 (0.49) | 2.244× | 0.6060 |
| `stablelm3` | `3.8.0` | `T/E` | 57.83 (0.38) | 104.56 | 518.72 (1.47) | 8.970× | 4.961× | 772.03 (0.72) | 1.488× | 2.1939 |
| `yi15` | `3.6.0` | `T/T` | 520.26 (0.10) | 532.55 | 570.44 (0.44) | 1.096× | 1.071× | 726.78 (0.08) | 1.274× | 0.0921 |

*Note: `triton_k/v`: `T` = `@triton.jit` fused unpack, `E` = eager fallback (`stablelm3` `head_dim=80` pads `V` to `96` and falls back to eager on `V`). `IQR` is the single width `Q3 − Q1` across the `15` repeat-level 32-step averages (`FP16_static`: `0.04–0.20 ms/step` on `2×T4`, `0.19–1.71 ms/step` on `1×T4`; `Triton_stream`: `0.14–1.13 ms/step` on `2×T4`, `0.54–3.73 ms/step` on `1×T4`). `Eager (n=5)` ran post-warmup in `ri=0..4` (potential drift confound; lower precision) and lies outside `Holm(3)`.*

### 2.1 Operating Regimes, `2×T4 GQA` Diagnostics & `H2` Validity Analysis (Descriptive)
Three sharply separated operating regimes appear across the `13` primary lineages:
1. **Single-GPU `1×T4 GQA` (`smollm3`, `phi4`, `nemotron4`, `n=3`, `torch 2.14.1+cu130, triton 3.8.0`):** Persistent storage compresses **`3.15×`**, decode peak delta compresses **`2.53–2.60×`** (`FP16_static` peak minus persistent = **`+0.065–0.098 GiB`**; `PackedInt4` Triton peak minus persistent = **`+0.112–0.191 GiB`**). `FP16_static` runs at **`49.4–65.3 ms/step`** vs `Triton_stream` **`90.5–138.5 ms/step`** (**`1.83–2.19×`** slowdown; Triton beats Eager by `2.24–2.52×`). This small `n=3` (plus `stablelm3` = `G=4` in Table 5 `tier_1xT4`) stratum shows `FP16_static` temporary `(peak_Δ − alloc_Δ) = 16.0–32.0 MiB` (`1.37–2.04 ms/layer`), consistent with fast `EFFICIENT_ATTENTION` dispatch, though in-situ SDPA operator traces were not logged and `G=4` is purely descriptive.
2. **Dual-GPU `2×T4 GQA` (`falcon3`, `glm4`, `granite3_kv`, `llama31`, `mistral`, `qwen3`, `yi15`, `n=7`, `triton 3.6.0`):** Despite identical **`3.15×`** persistent storage compression, all seven `2×T4 GQA` models show **`FP16_static` peak minus persistent = `+1.483–1.807 GiB`** and **`PackedInt4` Triton peak minus persistent = `+1.608–1.932 GiB`**, plus slow `FP16_static` decode (**`281.3–520.3 ms/step`** vs `Triton_stream` **`339.7–570.4 ms/step`**), yielding peak compression **`1.21–1.58×`** and relative `Triton_stream` overhead **`1.05–1.21×`**.
   - **Device-Map Check (Zero Offload on `mistral`; Consistent Elsewhere):** A direct Kaggle `2×T4` reload probe of `unsloth/mistral-7b-instruct-v0.3` (`max_memory={0: "8.5GiB", 1: "10.5GiB"}`) confirmed **`hf_device_map` values `['0', '1']`**, **`cpu/disk/meta` entries `{}`**, parameter devices `['cuda:0', 'cuda:1']`, and `GPU0=6.758 GiB, GPU1=6.750 GiB` (binary GiB; sum `= 13.508 GiB = 14.504 GB`, consistent with Table 1b's `14.563 GB` including `~0.059 GB` RoPE/buffers). Across all `13/13` primary lineages, `sum(weights_baseline_alloc_b) = 2·N_params + 0.000..0.067 GB` (Table 1b), **consistent with** full GPU residency (per-parameter device maps were not logged for the other 12 models during `v4`).
   - **Attention-Backend Hypothesis (`Consistent With SDPBackend.MATH`, Unverified In Situ):** On Colab `T4` (`torch 2.14.1+cu130`, `bs=4, q=1, kv=4096, h_q=32, h_kv=8, hd=128, fp16`), forcing `SDPBackend.EFFICIENT_ATTENTION` yields `0.701 ms/call` (`0.03 MiB`), whereas forcing `SDPBackend.MATH` yields `9.809 ms/call` (`898.12 MiB` temporary peak; linearly extrapolated to `T=4128`: `898.12 × 4128/4096 = 905.14 MiB` vs **`905.27 MiB`/GPU** observed on the four `32/8` Kaggle models — a `0.0144%` / `0.015%` gap). This signature is **consistent with** `enable_gqa=True` falling back to `SDPBackend.MATH` on Kaggle's `triton 3.6.0` runtime (while `MHA` `h_q=h_kv=32` bypasses `enable_gqa=True`). **Caveat:** actual Kaggle SDPA operator dispatch was *not* profiled in situ, the Kaggle `torch` version was not persisted in shard JSON, and the other three `2×T4 GQA` shapes (`falcon3 24/4 = 710.45 MiB`, `glm4 32/2 = 808.52 MiB`, `yi15 32/4 = 840.77 MiB`) were not individually microbenchmarked. These `7/13` models exhibit larger baseline overheads and ratios closer to unity; backend-specific attenuation remains an **unverified explanation** (no same-model counterfactual was measured).
3. **`MHA kvh=32` (`olmo2`, `deepseek_mha` on `2×T4`; `stablelm3` `hd=80` on `1×T4`, `n=3`):** Large `5.0–8.0 GiB` FP16 caches compress to `1.74–2.54 GiB` (`2.87–3.15×` storage, **`1.90–2.28×`** peak delta; on `2×T4 MHA`, `PackedInt4` peak minus persistent = **`+1.136–1.140 GiB`**, `FP16_static` peak minus persistent ≈ `0.39 GiB`; `full_unpack_ablation` balloons to `5.83–9.23 GiB`, worse than native `FP16`). Pre-allocated `FP16_static` cuts `DynamicCache.cat` decode latency by **`1.76–1.81×`** (`179.3 → 101.9`, `165.1 → 92.9`, `104.6 → 57.8 ms/step`). `Triton_stream` beats Eager by `2.95–2.96×` on `hd=128` (`1.49×` on `stablelm3` `hd=80`) yet carries **`3.97–4.10×`** (`8.97×` on `hd=80`) latency slowdown relative to `FP16_static`.

On **`H2`** (`Table 3`), once `H2O` is charged layer-shared `4·L + 4·k_keep` metadata/index bytes (Table 3b), **`H2` provides insufficient evidence of a systematic difference between `PackedInt4_KIVI` and byte-matched `H2O`** (`p_Holm(3)=0.612549`, `BCa 95% CI [-0.1975, 0.0110]`, `6 pos` favoring H2O / `7 neg` favoring KIVI; **equivalence was NOT tested** — no `TOST` margin was prespecified). Crucially, **`H2` exhibits substantial effect-size fragility:** `phi4` (`gate=0.0%`, `0/32` accuracy across all arms) produces a `-0.524044` nat outlier pulling the mean to `-0.037217` vs median `-0.000070`; **dropping `phi4` (`G=12`) reverses the mean sign to `+0.003352` nats** (`p_Holm(3)=0.775391`), and across all `13` `LOLO` drop-one folds `H2 p_Holm(3)` spans **`0.349–0.849`**. Six of `13` lineages score `< 70%` on the competence gate (`phi4=0.0%`, `deepseek_mha=2.1%`, `mistral=29.2%`, `stablelm3=35.4%`, `smollm3=66.7%`, `nemotron4=68.8%`); restricting descriptively to `gate>=70%` (`G=7`, Table 5) yields mean `H2 = +0.0028` nats (`p_Holm(3)=0.71875`; **`H1` and `H3` yield `p_Holm(3)=0.046875`, auto-downgraded to `reject=false` by the pre-declared `G < 8` rule**). Note `Wilcoxon` (`p=0.839355`, `W+=42, W-=49, W=42`) differs from sign-flip (`p=0.612549`) because `Wilcoxon` weights ranks whereas sign-flip weights raw nat magnitudes.

---

## 3. Quality-at-Matched-Physical-Bytes, `H2O` Byte Accounting & Bitwise Parity (`bs=1, T=4096`)

### Table 3. `PackedInt4` vs Fake-QDQ Parity & Matched-Byte Eviction (`KL(P_fp16 || Q_arm)`, nats)

| Lineage | Gate `%` | `KL(KIVI)` | `KL(Q10)` | `KL(FakeQDQ)` | `max\|z_pk-z_fk\|` | `KL(H2O_mb)` | `KL(Stream_mb)` | `H2 (KIVI-H2O)` | `Acc` `Nat / KIVI / H2O / Str` `%` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `deepseek_mha` | 2.1 | 0.01460 | 0.04605 | 0.01460 | 0.0000 | 0.02160 | 0.02917 | -0.00700 | 12.5 / 15.6 / 15.6 / 6.2 |
| `falcon3` | 100.0 | 0.00037 | 0.00734 | 0.00037 | 0.0000 | 0.00044 | 0.00051 | -0.00007 | 100.0 / 100.0 / 100.0 / 100.0 |
| `glm4` | 100.0 | 0.00081 | 0.23740 | 0.00081 | 0.0000 | 0.00027 | 0.00013 | 0.00054 | 100.0 / 96.9 / 100.0 / 100.0 |
| `granite3_kv` | 83.3 | 0.01568 | 0.07381 | 0.01568 | 0.0000 | 0.01170 | 0.01490 | 0.00398 | 87.5 / 90.6 / 81.2 / 81.2 |
| `llama31` | 91.7 | 0.01766 | 0.03746 | 0.01766 | 0.0000 | 0.00178 | 0.10656 | 0.01589 | 84.4 / 75.0 / 84.4 / 75.0 |
| `mistral` | 29.2 | 0.02915 | 0.12766 | 0.02915 | 0.0000 | 0.05118 | 0.04030 | -0.02203 | 40.6 / 34.4 / 37.5 / 43.8 |
| `nemotron4` | 68.8 | 0.01363 | 0.06147 | 0.01363 | 0.0000 | 0.00252 | 0.11154 | 0.01111 | 71.9 / 68.8 / 71.9 / 62.5 |
| `olmo2` | 72.9 | 0.00988 | 0.01650 | 0.00988 | 0.0000 | 0.08934 | 0.28998 | -0.07946 | 65.6 / 56.2 / 53.1 / 31.2 |
| `phi4` | 0.0 | 0.01975 | 0.04163 | 0.01975 | 0.0000 | 0.54379 | 0.58045 | -0.52404 | 0.0 / 0.0 / 0.0 / 0.0 |
| `qwen3` | 95.8 | 0.08690 | 0.01030 | 0.08690 | 0.0000 | 0.00286 | 0.05453 | 0.08403 | 96.9 / 93.8 / 96.9 / 100.0 |
| `smollm3` | 66.7 | 0.13705 | 0.10736 | 0.13705 | 0.0000 | 0.09362 | 0.11235 | 0.04344 | 62.5 / 59.4 / 50.0 / 50.0 |
| `stablelm3` | 35.4 | 0.02817 | 0.16307 | 0.02817 | 0.0000 | 0.03316 | 0.27124 | -0.00499 | 28.1 / 31.2 / 25.0 / 15.6 |
| `yi15` | 95.8 | 0.00773 | 0.03438 | 0.00773 | 0.0000 | 0.01294 | 0.19596 | -0.00521 | 90.6 / 90.6 / 87.5 / 81.2 |

### Table 3b. Exact Per-Layer `H2O` Matched Persistent-Byte Budget Examples (`T=4096, bs=1, g=32, r=32`)

| Example (`h_kv`, `d`) | `bpt` (B/tok) | `packed_layer_bytes` | `4·L` FP32 scores (B) | `4·k_keep` int32 idx (B) | `k_keep` tokens | `H2O` total (B) | Slack (B) | If per-head (`4·h_kv·L`) (B) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `deepseek_mha` (32,128) | 16,384 | 21,331,968 | 16,384 | 5,200 | 1,300 | 21,320,784 | 11,184 | 524,288 |
| `falcon3` (4,256) | 4,096 | 5,332,992 | 16,384 | 5,184 | 1,296 | 5,329,984 | 3,008 | 65,536 |
| `glm4` (2,128) | 1,024 | 1,333,248 | 16,384 | 5,120 | 1,280 | 1,332,224 | 1,024 | 32,768 |
| `granite3_kv` (8,128) | 4,096 | 5,332,992 | 16,384 | 5,184 | 1,296 | 5,329,984 | 3,008 | 131,072 |
| `smollm3` (4,128) | 2,048 | 2,666,496 | 16,384 | 5,164 | 1,291 | 2,665,516 | 980 | 65,536 |
| `stablelm3` (32,80) | 10,240 | 14,632,960 | 16,384 | 5,704 | 1,426 | 14,624,328 | 8,632 | 524,288 |

---

## 4. Confirmatory `Holm(3)` Inference & Sensitivity Strata

### Table 4. Clean `Holm(3)` Primary Family (`α = 0.05`, Exact `2^G` Two-Sided Sign-Flip, `family_id`-Sorted `10k BCa`)

| Hypothesis | `G` | Mean | Median | Geom-Mean / Median Ratio | `pos/neg/tie` | `k_2s / 2^G` | `p_raw` | `p_Holm(3)` | `p_Bonf(3)` | Wilcoxon `p_2s` (`W+`, `W-`, `W=min`) | `10k BCa 95% CI` | Decision (`α=0.05`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `H1` `ln(pk_tri/pk_fp16)` | 13 | -0.593436 | -0.457155 | `0.552×` / `0.633×` | 0/13/0 | 2/8192 | 0.000244 | **0.000732** | 0.000732 | 0.000244 (`0/91/0`) | `[-0.7348, -0.4569]` | **REJECT H0** |
| `H2` `KL(KIVI)-KL(H2O_mb)` | 13 | -0.037217 | -0.000070 | N/A (nats) | 6/7/0 | 5018/8192 | 0.612549 | **0.612549** | 1.000000 | 0.839355 (`42/49/42`) | `[-0.1975, 0.0110]` | **FAIL TO REJECT†** |
| `H3` `ln(t_tri/t_fp16)` | 13 | 0.624171 | 0.188655 | `1.867×` / `1.208×` | 13/0/0 | 2/8192 | 0.000244 | **0.000732** | 0.000732 | 0.000244 (`91/0/0`) | `[0.3348, 1.0631]` | **REJECT H0** |

*†`H2` `FAIL TO REJECT` indicates **insufficient evidence of a systematic difference — NOT equivalence** (`TOST` was not prespecified or tested; `BCa 95% CI [-0.1975, 0.0110]`). `H1`/`H3` rejections represent two-sided **sign-symmetry null rejections** conditional on independent lineages (all `13/13` negative on `H1`, `13/13` positive on `H3`); note `llama31`/`mistral` share identical KV shapes (`H1` tied exactly — handled via Wilcoxon average ranks; deduplicated `G=12` gives `p_Holm(3)=0.001465`) and `7/13` share the `2×T4 GQA` runtime regime, so **effective independent sample size may be below `13` and is unestimated**.*

### Table 5. Sensitivity Strata (EXPLORATORY — Outside Primary `Holm(3)`)

| Stratum (NON-PRIMARY / EXPLORATORY) | `G` | Tier | `H1` mean (`p_Holm(3)`) | `H2` mean (`p_Holm(3)`) | `H3` mean (`p_Holm(3)`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `fp16_finite_only` | 13 | `GE8_EXPLORATORY` | -0.5934 (`0.00073`) | -0.0372 (`0.61255`) | 0.6242 (`0.00073`) |
| `gate_pass_70pct_only` | 7 | `DOWNGRADED_LT8*` | -0.4365 (`0.04688`) | 0.0028 (`0.71875`) | 0.3139 (`0.04688`) |
| `tier_1xT4` | 4 | `DOWNGRADED_LT8*` | -0.8645 (`0.37500`) | -0.1186 (`0.87500`) | 1.0844 (`0.37500`) |
| `tier_2xT4` | 9 | `GE8_EXPLORATORY` | -0.4730 (`0.01172`) | -0.0010 (`0.85547`) | 0.4196 (`0.01172`) |
| `attn_GQA_le8` | 10 | `GE8_EXPLORATORY` | -0.5442 (`0.00586`) | -0.0392 (`0.88477`) | 0.3131 (`0.00586`) |
| `attn_MHA_kvh32` | 3 | `DOWNGRADED_LT8*` | -0.7577 (`0.75000`) | -0.0305 (`0.75000`) | 1.6611 (`0.75000`) |
| `triton_both_kv_only` | 12 | `GE8_EXPLORATORY` | -0.5893 (`0.00146`) | -0.0399 (`0.62744`) | 0.4934 (`0.00146`) |

*Note: `DOWNGRADED_LT8*` = `DOWNGRADED_DESCRIPTIVE_LT8_LINEAGES`: pre-declared `G < 8` auto-downgrade overrides nominal `p_Holm(3) < 0.05` (specifically `gate_pass_70pct_only`, `G=7`, `H1` and `H3` `p_Holm(3) = 0.046875`, `reject_holm3 = false`; `H2` `p_Holm(3) = 0.71875`). Note `tier_1xT4` (`G=4`) includes `stablelm3` (`MHA hd=80`) alongside the `n=3` `1×T4 GQA` models. `GE8_EXPLORATORY` strata have `G >= 8` but remain strictly exploratory outside the primary family.*

### Secondary Comparisons (Outside `Holm(3)` — **5 Uncorrected Tests, Descriptive Only**)
- **`KL(PackedInt4_Q10) − KL(PackedInt4_KIVI)`:** mean `0.044850` nats, `pos/neg=11/2`, uncorrected `p_2s_flip=0.047852`.
- **`KL(PackedInt4_KIVI) − KL(Streaming_matched)`:** mean `-0.109711` nats, `pos/neg=4/9`, uncorrected `p_2s_flip=0.023682`.
- **`ln(t_Triton / t_Eager)` (`bs=4, T=4096`):** mean `-0.577901` (**geom-mean Triton speedup vs Eager `1.78×`**), `pos/neg=0/13`, uncorrected `p_2s_flip=0.000244`.
- **`H1` vs default `DynamicCache.cat` (`ln(pk_tri / pk_dyn)`):** mean `-0.599151` (**geom-mean memory ratio `0.549×`**), `pos/neg=0/13`, uncorrected `p_2s_flip=0.000244`.
- **`H3` vs default `DynamicCache.cat` (`ln(t_tri / t_dyn)`):** mean `0.410386` (**geom-mean slowdown `1.507×`**, median `1.146×`), `pos/neg=13/0`, uncorrected `p_2s_flip=0.000244`.

### Table 6. `SWA` Controls & Zero-`KV` Engineering No-Op Control

| Control (`model_id`) | Role / `SWA` | `FP16` finite | Exact Cells | `bs1 T=4096` Stor. `×` | `bs1 T=4096` Peak `×` | `bs1 T=8192` Stor. `×` | `KL(KIVI)` | `KL(H2O_mb)` | `max\|z_pk-z_fk\|` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `gemma2_swa` (`unsloth/gemma-2-9b-it`) | SWA=4096 | YES | `1/1` | 3.12× | 2.23× | OOM‡ | 0.00306 | 0.00196 | 0.0000 |
| `starcoder2_swa` (`bigcode/starcoder2-7b`) | SWA=4096 | YES | `2/2` | 3.10× | 1.65× | 6.19× | 0.00783 | 0.00961 | 0.0000 |
| `gemma3_swa` (`unsloth/gemma-3-4b-it`) | SWA=1024 | NO† | `2/2`* | 8.17× | 1.99× | 11.88× | — | — | — (non-finite†) |
| `mamba2_0kv` (`AntonV/mamba2-2.7b-hf`) | Zero-KV (`inferred=0`) | YES | N/A | N/A | N/A | N/A | noop=0.0 | — | — |

*†`NO†` (`gemma3_swa`, `SWA=1024`): non-finite `FP16` logits/activations under `transformers 5.20.2` on `sm_75`, hence excluded from finite logit parity (`15/15`) and `KL` metrics (allocator byte counts remain exact because shapes/dtypes are unaffected by NaN/Inf values; marked `2/2*` in Table 6). Both `gemma3_swa` (`8.17×` at `T=4096`, `11.88×` at `T=8192`) and `starcoder2_swa` (`6.19×` at `T=8192`, `536.9 MB → 86.7 MB`) exhibit **backing-storage inflation artifacts** because HuggingFace `DynamicCache` retains full-sequence backing buffers on sliding layers even when active views slice to `SWA`; these are NOT algorithmic compression gains. ‡`gemma2_swa` `bs1 T=8192`: `OOM_INFEASIBLE` (`CUDA out of memory`, `2.00 GiB` request exceeded `1.4 GiB` remaining on `GPU0` during eager softcap attention). `mamba2_0kv` (`AntonV/mamba2-2.7b-hf`): zero-KV no-op engineering assertion verified (`inferred_attn_layer_count == 0`, `linear_exclusion_ok == True`, `max_noop_diff == 0.0` exact FP32 logit equality).*

---

## 5. Limitations & Threats to Validity

1. **Architecture, Provider & Unverified `SDPA` Backend Scope (`sm_75` Only):** Results reflect `Tesla T4 (sm_75)` native `FP16 + SDPA` without `FlashAttention-2`. The `1×T4` (`torch 2.14.1+cu130, triton 3.8.0`) vs `2×T4` (`Kaggle torch build [not persisted], triton 3.6.0`) split confounds hardware count, model size, provider, PyTorch build, and Triton version; `7/13` `2×T4 GQA` models display a memory/latency signature consistent with `SDPBackend.MATH` fallback (not profiled in situ; see §2.1). Fused unpack-inside-attention (`Q·dequant(K)`) **might reduce `H3` overhead (untested hypothesis)**.
2. **Task Scope & Gate Competence (`H2`):** Quality evaluation tests single-fact update/stale discrimination (`Template A`, `T=4096, bs=1`, `32` eval queries); free-form reasoning, code generation, and multi-hop QA remain outside this benchmark. Six of `13` primary lineages score `< 70%` on the native gate (`phi4=0.0%`, `deepseek_mha=2.1%`, `mistral=29.2%`, `stablelm3=35.4%`, `smollm3=66.7%`, `nemotron4=68.8%`), driving `H2` outlier sensitivity.
3. **Unpack Materialization & Multi-GPU Transfer Overhead:** Our layer-streaming engine unpacks `K` via `@triton.jit` followed by `.transpose(-1, -2).contiguous()` before `SDPA`. On `2×T4`, decode latency also includes cross-GPU activation transfers between `cuda:0` and `cuda:1`.
4. **Governance & Runtime Provenance:** Pre-specification is locally SHA-pinned (`OMRI_PAPER16_KVCACHE_PACKED_INT4_V121`, two-sided `Holm(3)` tests without directional pre-commitment on `H3`), not externally registered on OSF. All Zenodo deposits are self-deposited preprints. Note Kaggle `v4` shard JSONs did not persist the exact `torch` build or `pip freeze` hash (reproducibility gap; scheduled for persistence in `v1.2.2`). Cloud container version strings (`transformers 5.20.2`, `torch 2.14.1+cu130`, `triton 3.6.0/3.8.0`, `NumPy 2.5.4`) reflect exact live runtime outputs observed on `2026-12-23`.
5. **Statistical Assumptions, Independence & `LOLO` Fragility:** Exact `2^G` sign-flip permutation p-values assume independence across lineages and sign-symmetry under the null. `llama31`/`mistral` share identical KV shapes (`H1` identical, deduplicated `G=12` yields `p_Holm(3)=0.001465`), and `7/13` share the `2×T4 GQA` runtime regime, so **effective independent sample size may be below `13` and is unestimated**. `LOLO` instability of `H2` (`p ∈ [0.349, 0.849]`) is documented in Appendix A.

---

## References

1. Liu, Z. et al. (2024). *KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache.* ICML 2024 (`g=32, r=32` group/residual convention).
2. Zhang, Z. et al. (2023). *H2O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models.* NeurIPS 2023.
3. Xiao, G. et al. (2024). *Efficient Streaming Language Models with Attention Sinks (StreamingLLM).* ICLR 2024.
4. Dao, T. et al. (2022). *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness.* NeurIPS 2022.
5. PyTorch Team (2023–2026). *`scaled_dot_product_attention` (`SDPA`) & CUDA Caching Allocator (`expandable_segments`).* PyTorch Documentation.
6. Tillet, P., Kung, H. T., & Cox, D. (2019). *Triton: An Intermediate Language and Compiler for Tiled Neural Network Computations.* MAPL 2019.
7. Holm, S. (1979). *A Simple Sequentially Rejective Multiple Test Procedure.* Scandinavian Journal of Statistics, 6(2), 65–70.
8. Efron, B. (1987). *Better Bootstrap Confidence Intervals (BCa).* JASA, 82(397), 171–185.

---

## Appendix A. Leave-One-Lineage-Out (`LOLO`) Robustness (`p_Holm(3)`, `G=12`)

| Dropped Lineage | `H1 p` | `H2 p` | `H3 p` |
| :--- | :---: | :---: | :---: |
| `deepseek_mha` | `0.001465` | `0.631348` | `0.001465` |
| `falcon3` | `0.001465` | `0.612793` | `0.001465` |
| `glm4` | `0.001465` | `0.610840` | `0.001465` |
| `granite3_kv` | `0.001465` | `0.600098` | `0.001465` |
| `llama31` | `0.001465` | `0.566895` | `0.001465` |
| `mistral` | `0.001465` | `0.689941` | `0.001465` |
| `nemotron4` | `0.001465` | `0.576660` | `0.001465` |
| `olmo2` | `0.001465` | `0.849121` | `0.001465` |
| `phi4` | `0.001465` | `0.775391` | `0.001465` |
| `qwen3` | `0.001465` | `0.349121` | `0.001465` |
| `smollm3` | `0.001465` | `0.475098` | `0.001465` |
| `stablelm3` | `0.001465` | `0.627441` | `0.001465` |
| `yi15` | `0.001465` | `0.628418` | `0.001465` |

## Appendix B. Lineage Vectors Rounded to Six Decimal Places (`family_id`-Sorted; full precision in JSON)

| `family_id` | `H1_streaming_peak_kv_delta_log_ratio` | `H2_quality_packed_kivi_minus_matched_h2o_kl` | `H3_decode32_latency_log_ratio_triton_vs_fp16` |
| :--- | :---: | :---: | :---: |
| `deepseek_mha` | `-0.806633` | `-0.006998` | `1.411319` |
| `falcon3` | `-0.401175` | `-0.000070` | `0.188655` |
| `glm4` | `-0.190485` | `0.000537` | `0.048098` |
| `granite3_kv` | `-0.457155` | `0.003980` | `0.164705` |
| `llama31` | `-0.394262` | `0.015886` | `0.161683` |
| `mistral` | `-0.394262` | `-0.022026` | `0.167777` |
| `nemotron4` | `-0.930898` | `0.011109` | `0.785912` |
| `olmo2` | `-0.823398` | `-0.079460` | `1.378133` |
| `phi4` | `-0.954373` | `-0.524044` | `0.751890` |
| `qwen3` | `-0.427169` | `0.084034` | `0.164051` |
| `smollm3` | `-0.929756` | `0.043437` | `0.606047` |
| `stablelm3` | `-0.643079` | `-0.004987` | `2.193887` |
| `yi15` | `-0.362026` | `-0.005213` | `0.092064` |

---

*Released with `OMRI v1.2.1` (`Apache-2.0` software, `CC-BY-4.0` paper/data). Reproducible via `benchmarks/scripts/omri_p16_02_run_kaggle_2xt4.py`, `benchmarks/scripts/omri_p16_02e_v4_clean_systems.py`, and `benchmarks/scripts/omri_p16_02b_aggregate.py`.*

# Changelog

All notable changes to **`OMRI` (`Open LLM MRI`)** are documented in this file.
Versioning follows strict sequential Semantic Versioning (`1.0.5 -> 1.0.6 -> 1.1.0 -> 1.1.1 -> 1.1.2 -> 1.1.3 -> 1.1.4 -> 1.1.5 -> 1.1.6 -> 1.1.7 -> 1.1.8 -> 1.1.9 -> 1.2.0 -> 1.2.1 -> 1.2.2 -> 1.2.3 -> 1.2.4 -> 1.2.5 -> 1.2.6 -> 1.2.7 -> 1.2.8 -> 1.2.9 -> 1.3.0 -> 1.3.1 -> 1.3.2 -> 1.3.3 -> 1.3.4 -> 1.3.5 -> 1.3.6 -> 1.3.7 -> 1.3.8`).

---

## [`1.3.8`] — 2027-01-02

**CERN Zenodo:** Concept DOI [`10.5281/zenodo.25320884`](https://doi.org/10.5281/zenodo.25320884) · Version DOI [`10.5281/zenodo.25901299`](https://doi.org/10.5281/zenodo.25901299) (standalone Preprint #37: [`10.5281/zenodo.25901337`](https://doi.org/10.5281/zenodo.25901337); prereg v2: [`10.5281/zenodo.25894352`](https://doi.org/10.5281/zenodo.25894352), parent v1: [`10.5281/zenodo.25893952`](https://doi.org/10.5281/zenodo.25893952); previous `v1.3.7`: [`10.5281/zenodo.25873616`](https://doi.org/10.5281/zenodo.25873616))

### Added & Operational Self-Correction (Preprint #37: `OMRI-INT4-LGC-CLOCKLOCK-CAUSAL-CROSSOVER` — `69` Python Modules, `34` Instrument Modules)
- **`omri/instruments/int4_lgc_clocklock_causal_mri.py` (byte-identical to prereg v2 [`10.5281/zenodo.25894352`](https://doi.org/10.5281/zenodo.25894352), `SHA-256: e698a270b41b14cfe57d9c3798fb6465350a73944b30b441314c2b3f3ce51b7f`):** Returns `"enabled": True` from Day 1 with zero top-level `torch` imports. Keeps all five prior locked `#33–#36` / verifier files **100% byte-identical**. Corrects `#36`'s untested `-lgc` assumption (`uid=0(root)`, `nvidia-smi -pm 1 / -lgc / -rgc rc=0`).
- **Full Suite Integration (`33` Binary CI Gates, `Diff v2`, `HTML5 Atlas #9–#26, #33–#37`, `MCP 7/34`, `40/40` Canonical Tests):** Wired across `ScanConfig`, `cli.py` (`--int4-lgc-clocklock-mri`, `--int4-lgc-clocklock-jsonl`), `fuse.py` (`int4_lgc_clocklock_conservation_pass`), `diff.py` (`INT4_LGC_CLOCKLOCK_DRIFT`), `atlas.py`, `quant_mri.py` (`max_lgc_clocklock_h1_diff_elast`), `mcp_server.py` (`34` instruments), `upcast_report_to_v138`, and `test_40_v1_3_8_int4_lgc_clocklock_causal`.

---

## [`1.3.7`] — 2027-01-01

**CERN Zenodo:** Concept DOI [`10.5281/zenodo.25320884`](https://doi.org/10.5281/zenodo.25320884) · Version DOI [`10.5281/zenodo.25873616`](https://doi.org/10.5281/zenodo.25873616) (previous `v1.3.6`: [`10.5281/zenodo.25872323`](https://doi.org/10.5281/zenodo.25872323); standalone Preprint #36 unchanged: [`10.5281/zenodo.25872373`](https://doi.org/10.5281/zenodo.25872373))

### Fixed (Integration Hotfix — Zero Changes to Pre-Registered `#33–#36` Modules or Preprint `#36` Science)
- **Live `int4_tilen_splitk_conservation_pass` Gate & Atlas `#36` Trigger (`omri/cli.py`, `omri/report/fuse.py`, `omri/report/atlas.py`):** In `v1.3.6`, the live Colab `T4` PyPI replication notebook caught that `run_int4_tilen_splitk_g2rev_mri_suite()` returns `"suite": "int4_tilen_splitk_g2rev_mri"` without `"enabled": True`, causing `fuse.py` to skip the 32nd binary CI gate (`int4_tilen_splitk_conservation_pass`) and `atlas.py` to skip row `#36` when invoked directly without a custom JSONL path. Keeping all four pre-registered modules (`#33` `d1f67206...`, `#34` `d27e818e...`, `#35` `ce05051a...`, `#36` `a8936ede...`) and `verify_paper36_numbers.py` (`77ade3e6...`) **100% byte-identical**, `fuse.py` and `atlas.py` now also match `suite == "int4_tilen_splitk_g2rev_mri"` and `cli.py` sets `enabled=True`. Added `upcast_report_to_v137` (with `v136..v106` aliases) and strengthened `test_39_v1_3_6_int4_tilen_splitk_g2rev` to assert the real `run_int4_tilen_splitk_g2rev_mri_suite()` return dict triggers both the 32nd gate and Atlas row `#36`.

---

## [`1.3.6`] — 2027-01-01

**CERN Zenodo:** Concept DOI [`10.5281/zenodo.25320884`](https://doi.org/10.5281/zenodo.25320884) · Version DOI [`10.5281/zenodo.25872323`](https://doi.org/10.5281/zenodo.25872323) (standalone Preprint #36: [`10.5281/zenodo.25872373`](https://doi.org/10.5281/zenodo.25872373); prereg: [`10.5281/zenodo.25860870`](https://doi.org/10.5281/zenodo.25860870); previous `v1.3.5`: [`10.5281/zenodo.25854200`](https://doi.org/10.5281/zenodo.25854200))

### Added & Empirical Diagnosis (Preprint #36: `OMRI-INT4-TILEN-SPLITK-FACTORIAL-AND-G2REV` — `68` Python Modules, `33` Instrument Modules)
- **`omri/instruments/int4_tilen_splitk_g2rev_mri.py` (byte-identical to pre-reg DOI [`10.5281/zenodo.25860870`](https://doi.org/10.5281/zenodo.25860870), `SHA-256: a8936ede7ef42eb257c82810335681b7f10d4b2a1663b0da60949828b1fe0ad5`):** Keeps frozen `#33` (`d1f6720607cdcee544561c949bed9b6526fcd508c6e403cb88b90f7e91fa863c`), `#34` (`d27e818ed8e21b5abcac28218b71708dfd95b8b1b0c9e53ce828793cb9543be0`), and `#35` (`ce05051aa6c67776ed498af209e6eed0ec8f0f6d6a221c5a64973955b99dc8e7`) **100% byte-identical**. Implements pre-DOI common-support `0`-spill `TILE_N in {16,32} x S in {16,32} x num_warps in {2,4,8}` factorial (`8 select / 8 eval` disjoint randomized blocks), matched-pair `H1/H2` factor estimators, OLS affine replay curve (`1/2/5/10/20x`), `64 MiB` cold-L2 flush delta, and Chrome-trace leaf `stage1/stage2/wall_span/gap_us` accounting.
- **Full Suite Integration (`32` Binary CI Gates, `Diff v2`, `HTML5 Atlas #9–#26, #33–#36`, `MCP 33 Instruments`, `39/39` Canonical Tests):** Integrated `int4_tilen_splitk_g2rev_mri` across `ScanConfig`, `cli.py` (`--int4-tilen-splitk-mri`, `--int4-tilen-splitk-jsonl`), `fuse.py` (`int4_tilen_splitk_conservation_pass`), `diff.py` (`INT4_TILEN_SPLITK_DRIFT`), `atlas.py`, `quant_mri.py` (`max_tilen_splitk_h3_iso8k_log_lat`), `mcp_server.py` (`33` instruments), `upcast_report_to_v136`, and `test_39_v1_3_6_int4_tilen_splitk_g2rev`.

---

## [`1.3.5`] — 2026-12-31

**CERN Zenodo:** Concept DOI [`10.5281/zenodo.25320884`](https://doi.org/10.5281/zenodo.25320884) · Version DOI [`10.5281/zenodo.25854200`](https://doi.org/10.5281/zenodo.25854200) (standalone Preprint #35: [`10.5281/zenodo.25854243`](https://doi.org/10.5281/zenodo.25854243); prereg: [`10.5281/zenodo.25840055`](https://doi.org/10.5281/zenodo.25840055); previous `v1.3.4`: [`10.5281/zenodo.25835076`](https://doi.org/10.5281/zenodo.25835076))

### Added & Empirical Self-Correction (Preprint #35: `OMRI-INT4-GQA-WARPSWEEP-AND-ORDERCTRL` — `67` Python Modules, `32` Instrument Modules)
- **`omri/instruments/int4_gqa_warpsweep_orderctrl_mri.py` (byte-identical to pre-reg DOI [`10.5281/zenodo.25840055`](https://doi.org/10.5281/zenodo.25840055), `SHA-256: ce05051aa6c67776ed498af209e6eed0ec8f0f6d6a221c5a64973955b99dc8e7`):** Keeps frozen `#33` (`d1f6720607cdcee544561c949bed9b6526fcd508c6e403cb88b90f7e91fa863c`) and frozen `#34` (`d27e818ed8e21b5abcac28218b71708dfd95b8b1b0c9e53ce828793cb9543be0`) **100% byte-identical**. Implements symmetric `num_warps in {2, 4, 8}` sweeps with randomized-block held-out warp selection (`8` select / `8` disjoint eval blocks), historical `#25/#33` `FP16_SplitK nw=2/4` parity, counterbalanced `MHA AB/BA` order-control (`TOST ±0.002` log) + PTX SHA-256 check, `1× vs 10×` back-to-back CUDA-Graph replay differencing, and non-pow2 `head_dim in {96, 120}` diagnostic factorial.
- **Full Suite Integration (`31` Binary CI Gates, `Diff v2`, `HTML5 Atlas #9–#26, #33–#35`, `MCP 32 Instruments`, `38/38` Canonical Tests):** Integrated `int4_gqa_warpsweep_orderctrl_mri` across `ScanConfig`, `cli.py` (`--int4-gqa-warpsweep-mri`, `--int4-gqa-warpsweep-jsonl`), `fuse.py` (`int4_gqa_warpsweep_conservation_pass`), `diff.py` (`INT4_GQA_WARPSWEEP_DRIFT`), `atlas.py`, `quant_mri.py` (`max_warpsweep_heldout_iso8k_log_lat`), `mcp_server.py` (`32` instruments), `upcast_report_to_v135`, and `test_38_v1_3_5_int4_gqa_warpsweep_orderctrl`.

---

## [`1.3.4`] — 2026-12-31

**CERN Zenodo:** Concept DOI [`10.5281/zenodo.25320884`](https://doi.org/10.5281/zenodo.25320884) · Version DOI [`10.5281/zenodo.25835076`](https://doi.org/10.5281/zenodo.25835076) (standalone Preprint #34: [`10.5281/zenodo.25835124`](https://doi.org/10.5281/zenodo.25835124); prereg: [`10.5281/zenodo.25832031`](https://doi.org/10.5281/zenodo.25832031); previous `v1.3.3`: [`10.5281/zenodo.25822503`](https://doi.org/10.5281/zenodo.25822503))

### Added (Preprint #34: `OMRI-INT4-GQA-FUSED-8K` — `66` Python Modules, `31` Instrument Modules)
- **`omri/instruments/int4_gqa_fused_decode_mri.py` (byte-identical to pre-reg DOI [`10.5281/zenodo.25832031`](https://doi.org/10.5281/zenodo.25832031), `SHA-256: d27e818ed8e21b5abcac28218b71708dfd95b8b1b0c9e53ce828793cb9543be0`):** Reverses the `#33` Turing INT4 decode penalty while keeping frozen `#33` `ragged_int4_splitk_mri.py` (`d1f6720607cdcee544561c949bed9b6526fcd508c6e403cb88b90f7e91fa863c`) **100% byte-identical** as the in-process `V00` control. Introduces coalesced `[n_blks, 16, D]` K layout (`uint16` bit-exact transpose), algebraically factorized `QK` dot product, single-pass coalesced `V` with `tl.join`, `Q_TILE<=2` GQA grouping, `num_warps=2/4/8` (`0` spills across `42/42` synthetic `(hd, G)` cells), and static-pointer CUDA-Graph dispatch (`S=32`).
- **`omri/instruments/int4_gqa_fused_decode_suite.py` (`--int4-gqa-fused-mri`, `--int4-gqa-fused-jsonl`):** Companion production suite wrapper (`zero_kv_control`-aware) and offline JSONL validator checking `tol=0` backing bytes, `0` spills, `k_transpose_bitexact`, and conservative equal-byte pairing.
- **Full Suite Integration (`30` Binary CI Gates, `Diff v2`, `HTML5 Atlas #9–#26, #33, #34`, `MCP 31 Instruments`, `37/37` Canonical Tests):** Integrated `int4_gqa_fused_decode_mri` across `ScanConfig`, `cli.py`, `fuse.py` (`int4_gqa_fused_conservation_pass`), `diff.py` (`INT4_GQA_FUSED_DRIFT`), `atlas.py`, `quant_mri.py` (`max_int4_gqa_v11_over_fp16_log_lat`), `mcp_server.py` (`31` instruments), `upcast_report_to_v134`, and `test_37_v1_3_4_int4_gqa_fused_decode_and_suite`.

---

## [`1.3.3`] — 2026-12-30

**CERN Zenodo:** Concept DOI [`10.5281/zenodo.25320884`](https://doi.org/10.5281/zenodo.25320884) · Version DOI [`10.5281/zenodo.25822503`](https://doi.org/10.5281/zenodo.25822503) (standalone Preprint #33: [`10.5281/zenodo.25822548`](https://doi.org/10.5281/zenodo.25822548); prereg: [`10.5281/zenodo.25809392`](https://doi.org/10.5281/zenodo.25809392); previous `v1.3.2`: [`10.5281/zenodo.25680366`](https://doi.org/10.5281/zenodo.25680366))

### Added (Preprint #33: `OMRI-RAGGED-INT4-SPLITK-8K` — `64` Python Modules, `30` Instrument Modules)
- **`omri/instruments/ragged_int4_splitk_mri.py` (byte-identical to pre-reg DOI [`10.5281/zenodo.25809392`](https://doi.org/10.5281/zenodo.25809392), `SHA-256: d1f6720607cdcee544561c949bed9b6526fcd508c6e403cb88b90f7e91fa863c`):** Zero-materialization flat-packed ragged `uint8` `2x4-bit` INT4 (`KIVI_Q00` per-channel K & `Q10` per-token K, per-token V) KV-cache (`PackedRaggedInt4KVCache`) with rolling FP16 ring tail (`RES_CAP=64`), `libdevice.rint` deterministic flush kernels, and Turing `sm_75`-safe two-stage `@triton.jit` Split-K Flash-Decoding (`TILE_N=16` at `BLOCK_D >= 256`, `den_safe` Stage-2 combine, `84/84` synthetic `T4` parity checks passed).
- **`omri/instruments/ragged_int4_splitk_suite.py` (`--ragged-int4-splitk-mri`, `--ragged-int4-splitk-jsonl`):** Companion production suite wrapper & vectorized bit-exact bulk initializer (`build_fast_ragged_int4_cache`, `14/14` CPU `fp32` bit-exact across all `7` `head_dim ∈ {64,80,96,120,128,160,256}`), JSONL `tol=0` backing-byte/equal-byte validator, and `zero_kv_control`-safe suite entrypoint — keeping the pre-registered module strictly untouched.
- **Full Suite Integration (`29` Binary CI Gates, `Diff v2`, `HTML5 Atlas #9–#26, #33`, `MCP 30 Instruments`, `36/36` Canonical Tests):** Integrated `ragged_int4_splitk_mri` across `ScanConfig`, `cli.py`, `fuse.py` (`ragged_int4_splitk_conservation_pass`), `diff.py` (`RAGGED_INT4_SPLITK_DRIFT`), `atlas.py`, `quant_mri.py` (`max_ragged_int4_eqbyte_dkl_nats`), `mcp_server.py` (`30` instruments), `upcast_report_to_v133`, and `test_36_v1_3_3_ragged_int4_splitk_and_suite`.

---

## [`1.3.2`] — 2026-12-27

**CERN Zenodo:** Concept DOI [`10.5281/zenodo.25320884`](https://doi.org/10.5281/zenodo.25320884) · Version DOI [`10.5281/zenodo.25680366`](https://doi.org/10.5281/zenodo.25680366) (standalone Preprint #26: [`10.5281/zenodo.25680401`](https://doi.org/10.5281/zenodo.25680401); prereg: [`10.5281/zenodo.25675222`](https://doi.org/10.5281/zenodo.25675222); previous `v1.3.1`: [`10.5281/zenodo.25673285`](https://doi.org/10.5281/zenodo.25673285))

### Added (Preprint #26: `OMRI-LONGCTX-SPLITK-LAM75-CROSSOVER` — `62` Python Modules, `29` Instrument Modules)
- **`omri/instruments/longctx_splitk_mri.py` (`--longctx-splitk-mri`, `--longctx-splitk-jsonl`):** Externally pre-registered 2D long-context Split-K Flash-Decoding crossover map (`K in {512, 1024, 2048, 4096}` × `S in {1, 2, 4, 8, 16}`), Stage-2 `den_safe` empty-split hardening, independent per-model permutation seeds (`20270426 ^ sha256_int(family_id::model_id)`), paired block bootstrap `95%` CIs, separate-pass custom Triton `torch.profiler` traces, support-aligned `32`-step teacher-forced rollout tomography (`KL_roll32`, `KL_{16:31} - KL_{0:15}`, right-censored Kaplan-Meier `tau/32`), dual word/token `13`-gram shingle disjointness auditing, tokenizer-bank-collapsed sensitivity stratum (`G=14`), and prospective rank-3 zero-oracle `Holm(3)` (`H1_roll32_kl_consensus075_minus_adakv_a25`, `H2_static_kl_pyr_2x2_dir_x_split_did`, `H3_k4096_log_splitk_s8_over_1cta_fused`).
- **Stage-2 Kernel Hardening (`omri/instruments/splitk_rollout_ragged_mri.py`):** Replaced eager `acc_tot / l_tot` inside `tl.where` with `den_safe = tl.where(l_tot > 0.0, l_tot, 1.0)` and verified `K=500, S=16` trailing-empty splits & `k_len == 0` zero-safe outputs (`verify_den_safe_empty_split_k500_s16`).
- **Full Suite Integration (`28` Binary CI Gates, `Diff v2`, `HTML5 Atlas #9–#26`, `MCP 29 Instruments`, `35/35` Canonical Tests):** Integrated `longctx_splitk_mri` across `ScanConfig`, `cli.py`, `fuse.py` (`longctx_splitk_conservation_pass`), `diff.py` (`LONGCTX_SPLITK_DRIFT`), `atlas.py` (`#9–#26`), `quant_mri.py` (`max_longctx_roll32_cons075_vs_adakv_dkl_nats`), `mcp_server.py` (`29` instruments), `upcast_report_to_v132`, and `test_35_v1_3_2_longctx_splitk_crossover_roll32_and_km`.

---

## [`1.3.1`] — 2026-12-26

**CERN Zenodo:** Concept DOI [`10.5281/zenodo.25320884`](https://doi.org/10.5281/zenodo.25320884) · Version DOI [`10.5281/zenodo.25673285`](https://doi.org/10.5281/zenodo.25673285) (standalone Preprint #25: [`10.5281/zenodo.25673298`](https://doi.org/10.5281/zenodo.25673298); previous `v1.3.0`: [`10.5281/zenodo.25665785`](https://doi.org/10.5281/zenodo.25665785))

### Added (Preprint #25: `OMRI-SPLITK-2X2PYR-ROLLOUT` — `61` Python Modules, `28` Instrument Modules)
- **`omri/instruments/splitk_rollout_ragged_mri.py` (`--splitk-rollout-ragged-mri`, `--splitk-rollout-ragged-jsonl`):** Two-stage `@triton.jit` Split-K ragged Flash-Decoding, fused `O(1)`-launch scatter-append, complete `2x2` PyramidKV `(Direction x Split)` causal cube, support-aligned `16`-step teacher-forced rollout tomography, and `SHA-256` + `13`-gram prompt-bank disjointness auditing accompanying self-deposited **Preprint #25 (`OMRI-SPLITK-2X2PYR-ROLLOUT`)**:
  - **`SplitKRaggedKVCache` + 3 Turing (`sm_75`)-safe `@triton.jit` kernels:** fused `O(1)`-launch scatter-append (`grid=(H_KV,)`, `1` launch/layer, `0` `.item()` D2H syncs, `0` Python head loops, `0` `torch.cat`), Stage-1 Split-K ragged GQA partial online softmax (`grid=(H_Q, NUM_SPLITS)`), Stage-2 associative FP32 log-sum-exp combine (`grid=(H_Q,)`, `valid_s`-guarded against `(-inf) - (-inf)` NaNs and globally empty `k_len == 0` rows), and 5-way alias-deduplicated `storage_audit()` (`live_kv_payload_bytes`, `append_slack_bytes`, `metadata_bytes`, `splitk_workspace_bytes`, `total_backing_storage_bytes`);
  - **Complete `2x2` PyramidKV `(Direction x Split)` causal cube (`L=16..40`):** adds `inv_pyramid_kv_shared_propR_502` (`K^inv_l = K_{L-1-l}`, `R_l >= 125, A_l >= 124`, `0` blackout layers) alongside `pyramid_kv_shared_502`, `inv_pyramid_kv_shared_502`, `pyramid_kv_shared_propR_502`, and exploratory `pyramid_kv_shared_fixA_502` (`compute_pyramid_2x2_schedules`, `compute_pyramid_2x2_did_decomposition`);
  - **Support-aligned `16`-step teacher-forced autoregressive rollout & rank-3 `100%` deployable zero-oracle `Holm(3)` (`0` oracle arms, `G_min = 14`, neutral `EXPL-UNCORR-LT05` flag):** `H1_kl_pyr_2x2_dir_x_split_did`, `H2_kl_inv_propR_minus_pyr_propR`, `H3_roll16_kl_consensus05_minus_adakv_a25` (`summarize_teacher_forced_rollout_16`, `verify_holm3_contrast_matrix_rank`, `audit_prompt_bank_disjointness_and_shingles`).
- **Full Suite Integration (`27` Binary CI Gates, `Diff v2`, `HTML5 Atlas #9–#25`, `MCP 28 Instruments`, `34/34` Canonical Tests):**
  - Integrated `splitk_rollout_ragged_mri` across `ScanConfig`, `cli.py`, `fuse.py` (`splitk_rollout_ragged_conservation_pass`), `diff.py` (`SPLITK_ROLLOUT_RAGGED_DRIFT`), `atlas.py` (`#9–#25`), `quant_mri.py` (`max_splitk_roll16_cons05_vs_adakv_dkl_nats`), `mcp_server.py` (`28` instruments), `upcast_report_to_v131`, and `test_34_v1_3_1_splitk_rollout_2x2_pyramid_and_shingle_audit`.

---

## [`1.3.0`] — 2026-12-26

**CERN Zenodo:** Concept DOI [`10.5281/zenodo.25320884`](https://doi.org/10.5281/zenodo.25320884) · Version DOI [`10.5281/zenodo.25665785`](https://doi.org/10.5281/zenodo.25665785) (standalone Preprint #24: [`10.5281/zenodo.25665814`](https://doi.org/10.5281/zenodo.25665814); previous `v1.2.9`: [`10.5281/zenodo.25657326`](https://doi.org/10.5281/zenodo.25657326))

### Added (Preprint #24: `OMRI-PACKED-RAGGED-PYRREV-POWER` — `60` Python Modules, `27` Instrument Modules)
- **`omri/instruments/packed_ragged_pyrrev_mri.py` (`--packed-ragged-pyrrev-mri`, `--packed-ragged-pyrrev-jsonl`):** True flat-packed ragged `@triton.jit` KV-cache compaction (`1.000x` live FP16 payload bytes), PyramidKV mirror directionality & proportional-`R/A` causal dissection, sequential `16`-token decode timing, and `SHA-256` prompt-bank disjointness auditing accompanying self-deposited **Preprint #24 (`OMRI-PACKED-RAGGED-PYRREV-POWER`)**:
  - **`PackedRaggedKVCache` + `sm_75`-safe `@triton.jit` ragged GQA `L=1` decode kernel:** contiguous `[sum_m (K_m + slack), D]` flat K/V buffers, `cu_seqlens_k`, `cur_lens`, `kv_pos`, `NaN`-poisoned `+16`-token append slack (`0` `torch.cat` in timed loop), alias-deduplicated `untyped_storage().nbytes()` breakdown (`live_kv_payload_bytes`, `metadata_bytes`, `append_slack_bytes`);
  - **Exact-sum-conserving PyramidKV causal schedule family (`L=16..40`):** `pyramid_kv_shared_502` (bottom-heavy `R=249`), `inv_pyramid_kv_shared_502` (top-heavy exact mirror `K^inv_l = K_{L-1-l}`), `pyramid_kv_shared_propR_502` (`R_l = ceil((K_l-4)/2), A_l = floor((K_l-4)/2) >= 124`), and exploratory `pyramid_kv_shared_fixA_502` (`A_l=124`);
  - **Expanded `100%` deployable zero-oracle `Holm(3)` (`0` oracle arms, `G_min = 14`, neutral `EXPL-UNCORR-LT05` flag, descriptive `NOT INFERENTIAL` Wilcoxon / exact sign / Hodges-Lehmann / BCa CI):** `H1_kl_consensus05_minus_adakv_a25`, `H2_kl_inv_pyramid_minus_pyramid_502`, `H3_kl_pyramid_propR_minus_pyramid_502`.
- **Full Suite Integration (`26` Binary CI Gates, `Diff v2`, `HTML5 Atlas #9–#24`, `MCP 27 Instruments`, `33/33` Canonical Tests):**
  - Integrated `packed_ragged_pyrrev_mri` across `ScanConfig`, `cli.py`, `fuse.py` (`packed_ragged_pyrrev_conservation_pass`), `diff.py` (`PACKED_RAGGED_PYRREV_DRIFT`), `atlas.py` (`#9–#24`), `quant_mri.py` (`max_inv_pyramid_vs_pyramid_dkl_nats`), `mcp_server.py` (`27` instruments), `upcast_report_to_v130`, and `test_33_v1_3_0_packed_ragged_pyrrev_and_disjoint_audit`.

---

## [`1.2.9`] — 2026-12-26

**CERN Zenodo:** Concept DOI [`10.5281/zenodo.25320884`](https://doi.org/10.5281/zenodo.25320884) · Version DOI [`10.5281/zenodo.25657326`](https://doi.org/10.5281/zenodo.25657326) (standalone Preprint #23: [`10.5281/zenodo.25657351`](https://doi.org/10.5281/zenodo.25657351); previous `v1.2.8`: [`10.5281/zenodo.25650157`](https://doi.org/10.5281/zenodo.25650157))

### Added (Preprint #23: `OMRI-CONSENSUS-PYRAMID-PHYSMEM` — `59` Python Modules, `26` Instrument Modules)
- **`omri/instruments/consensus_pyramid_mri.py` (`--consensus-pyramid-mri`, `--consensus-pyramid-jsonl`):** Deployable zero-oracle head-consensus bridge vs. PyramidKV-inspired symmetric integer linear funnel vs. physical-rectangular-byte-matched `Ada-KV` & cordoned stratum-matched cross-head coupling tomography accompanying self-deposited **Preprint #23 (`OMRI-CONSENSUS-PYRAMID-PHYSMEM`)**:
  - **Block 1 (`role = "deployable_zero_oracle"`, `0` access to `i*_q`, `10` arms):** `consensus_lam{025,05,075}_w32_avg5_502`, `pyramid_kv_{shared,perhead}_502` (`K_l = 502 + trunc_0(249 * (L - 1 - 2*l) / (L - 1))`, exact zero-repair sum `502 * L` and mirror sum `1004`), `adakv_w32_avg5_a25_502`, and `shared_layer_padded_matched` (`M_l = max_m K^{Ada}_{l,m}`, exact physical rectangular KV-byte parity `4 * sum_l H_{kv,l} * D_l * M_l`);
  - **Block 2 (Strictly Cordoned `role = "mechanistic_oracle_diagnostic"`, excluded from `Holm(3)`):** `5x5` `(shared s_tilde_S quantile x query-distance quantile)` stratum-matched proportional-quota `sync_stratum_rand_bg_502` vs `desync_stratum_rand_bg_502` (`0.0` target-retention diff) + observational per-layer `Delta log Z_l` & post-`W_O` cross-head coherence `R_coh` (excluding `o_proj` bias);
  - **100% Deployable-Only Confirmatory `Holm(3)` (`0` oracle arms, `G_min = 10`):** `H1_kl_consensus05_minus_adakv_a25`, `H2_kl_adakv_a25_minus_shared_padded_matched`, `H3_kl_pyramid_shared_minus_shared_502`.
- **Full Suite Integration (`25` Binary CI Gates, `Diff v2`, `HTML5 Atlas #9–#23`, `MCP 26 Instruments`, `32/32` Canonical Tests):**
  - Integrated `consensus_pyramid_mri` across `ScanConfig`, `cli.py`, `fuse.py` (`consensus_pyramid_conservation_pass`), `diff.py` (`CONSENSUS_PYRAMID_EVICTION_DRIFT`), `atlas.py` (`#9–#23`), `quant_mri.py` (`max_consensus_vs_adakv_dkl_nats`), `mcp_server.py` (`26` instruments), `upcast_report_to_v129`, and `test_32_v1_2_9_consensus_pyramid_physmem_and_strata`.

---

## [`1.2.8`] — 2026-12-25

**CERN Zenodo:** Concept DOI [`10.5281/zenodo.25320884`](https://doi.org/10.5281/zenodo.25320884) · Version DOI [`10.5281/zenodo.25650157`](https://doi.org/10.5281/zenodo.25650157) (standalone Preprint #22: [`10.5281/zenodo.25650166`](https://doi.org/10.5281/zenodo.25650166); previous `v1.2.7`: [`10.5281/zenodo.25635676`](https://doi.org/10.5281/zenodo.25635676))

### Added (Preprint #22: `OMRI-HEAD-SYNC-VS-ADAKV` — `58` Python Modules, `25` Instrument Modules)
- **`omri/instruments/head_sync_adakv_mri.py` (`--head-sync-adakv-mri`, `--head-sync-adakv-jsonl`):** Target-pinned `2x2` causal-mediation tomography of the per-KV-head eviction penalty & matched-active-byte zero-oracle remedies (`Ada-KV` adaptive cross-head budget allocation + head-layer consensus bridge) accompanying self-deposited **Preprint #22 (`OMRI-HEAD-SYNC-VS-ADAKV`)**:
  - **Block 1 (`role = "mechanistic_oracle"`, dense `[1, H_kv, 502, D]`, `0` byte delta):** Target-pinned `2x2` `[Background in {Shared, PerHead} x Target in {Shared, PerHead}]` counterfactuals (`compute_target_pinned_2x2_mediation_keep_sets`, `compute_2x2_mediation_decomposition`) holding per-head binary target survival identical (`0.0` target-retention difference between `per_kv_head_502` and `sync_bg_perhead_target_502`, while verifying `own_head_mid_mass(PP) >= own_head_mid_mass(SP)` in every layer and head);
  - **Block 2 (`role = "deployable_zero_oracle"`, `0` access to `i*_q`, `sum_m K_{l,m} == H_kv * 502`):** Matched-active-byte `Ada-KV` (`compute_adakv_matched_active_keep_sets` at `alpha in {0.25, 0.50}`, raw post-`AvgPool` cross-head ranking, explicit 4D additive GQA mask `pack_ragged_perhead_kv_and_4d_mask` verified against unpadded per-head attention `verify_ragged_gqa_attention_vs_unpadded_torch`, disclosing both `active_payload_bytes` and `padded_dense_bytes`) and scale-invariant dense `[1, H_kv, 502, D]` `consensus_lam05_w32_avg5_502` (`compute_consensus_bridge_keep_sets`);
  - **Methodological & Statistical Suite:** `compute_sdpa_vs_eager_baseline_consistency`, `verify_mqa_7arm_identity`, and clean non-overlapping two-sided `Holm(3)` (`analyze_head_sync_adakv_holm3`: `H1_kl_bg_desync_perhead_minus_sync_bg_phtgt`, `H2_kl_adakv_a25_minus_perhead`, `H3_kl_adakv_a25_minus_shared`).
- **Full Suite Integration (`24` Binary CI Gates, `Diff v2`, `HTML5 Atlas #9–#22`, `MCP 25 Instruments`, `31/31` Canonical Tests):**
  - Integrated `head_sync_adakv_mri` across `ScanConfig`, `cli.py`, `fuse.py` (`head_sync_adakv_conservation_pass`), `diff.py` (`HEAD_SYNC_ADAKV_EVICTION_DRIFT`), `atlas.py` (`#9–#22`), `quant_mri.py` (`max_head_sync_adakv_vs_shared_dkl_nats`), `mcp_server.py` (`25` instruments), `upcast_report_to_v128`, and `test_31_v1_2_8_head_sync_mediation_and_adakv_ragged_mask`.

---

## [`1.2.7`] — 2026-12-25

**CERN Zenodo:** Concept DOI [`10.5281/zenodo.25320884`](https://doi.org/10.5281/zenodo.25320884) · Version DOI [`10.5281/zenodo.25635676`](https://doi.org/10.5281/zenodo.25635676) (standalone Preprint #21: [`10.5281/zenodo.25635691`](https://doi.org/10.5281/zenodo.25635691); previous `v1.2.6`: [`10.5281/zenodo.25625989`](https://doi.org/10.5281/zenodo.25625989))

### Added (Preprint #21: `OMRI-PERHEAD-AND-SPAN-KV` — `57` Python Modules, `24` Instrument Modules)
- **`omri/instruments/perhead_span_kv_mri.py` (`--perhead-span-kv-mri`, `--perhead-span-kv-jsonl`):** Matched-byte (`[1, H_kv, 502, D]`, `0` extra VRAM bytes, uncompacted post-RoPE rotation angles) native GQA/MHA per-KV-head vs. shared-layer granularity & `2x3` fact-span width (`w=1` isolated spike vs. contiguous `w=5` non-homoglyph code span) × 1D pooling (`k=1` unpooled, `k=5 avg_pool1d`, `k=5 max_pool1d`) KV-cache eviction tomography accompanying self-deposited **Preprint #21 (`OMRI-PERHEAD-AND-SPAN-KV`)**:
  - Native per-KV-head selection (`compute_perhead_or_shared_keep_and_telemetry`, `slice_per_kv_head_kv_tensors`) with `MQA (H_kv == 1)` bit-exact `0.0` physical identity verification (`verify_mqa_perhead_shared_identity`);
  - Exact `F.max_pool1d` parity (`max_pool1d_pad_neginf_np` with `-inf` boundary padding) + in-situ verified contiguous `w=5` vs. matched-center `w=1` `2x2` evaluation bank (`verify_contiguous_span5_pools`, `build_span5_vs_w1_matched_2x2_items`, asserting `dL == 0`, `Hamming == 1/5`, and `Hamming_window(W=64) == 0`);
  - Zero-heuristic unmodified HuggingFace `eager` per-KV-head `[H_kv, T]` & shared `[T]` fidelity audit (`compute_perhead_hook_vs_eager_fidelity`, removing `#20`'s `param_gib >= 9.5` `eager_h1` proxy and reserving `eager_h1` strictly for real `OutOfMemoryError`);
  - Clean non-overlapping two-sided `Holm(3)` on downstream `FP64 KL(P_full || Q)` (`analyze_perhead_span_kv_holm3`: `H1_kl_perhead_minus_shared_snapkv_w32`, `H2_kl_span5_vs_w1_x_avg5_vs_k1_perhead`, `H3_kl_max5_minus_avg5_w1_perhead`).
- **Full Suite Integration (`23` Binary CI Gates, `Diff v2`, `HTML5 Atlas #9–#21`, `MCP 24 Instruments`, `30/30` Canonical Tests):**
  - Integrated `perhead_span_kv_mri` across `ScanConfig`, `cli.py`, `fuse.py` (`perhead_span_kv_conservation_pass`), `diff.py` (`PERHEAD_SPAN_KV_EVICTION_DRIFT`), `atlas.py` (`#9–#21`), `quant_mri.py` (`max_perhead_vs_shared_snapkv_dkl_nats`), `mcp_server.py` (`24` instruments), `upcast_report_to_v127`, and `test_30_v1_2_7_perhead_span_kv_and_maxpool`.

---

## [`1.2.6`] — 2026-12-25

**CERN Zenodo:** Concept DOI [`10.5281/zenodo.25320884`](https://doi.org/10.5281/zenodo.25320884) · Version DOI [`10.5281/zenodo.25625989`](https://doi.org/10.5281/zenodo.25625989) (standalone Preprint #20: [`10.5281/zenodo.25626007`](https://doi.org/10.5281/zenodo.25626007))

### Added (Preprint #20: `OMRI-EVICT-POLICY-X-SCRIPT` — `56` Python Modules, `23` Instrument Modules)
- **`omri/instruments/evict_policy_x_script_mri.py` (`--evict-policy-x-script-mri`, `--evict-policy-x-script-jsonl`):** Matched-budget (`K=502`, identical `S=4, R=249, A=249` protected set across all scored policies, uncompacted RoPE `position_ids`) eviction policy family × script-switch salience crossover & window-vs-pooling telescoping tomography accompanying self-deposited **Preprint #20 (`OMRI-EVICT-POLICY-X-SCRIPT`)**:
  - `7` live-decoded policies (`h2o_502`, `h2o_w32_502`, `snapkv_w32_502`, `tova_502`, `keyl2_min_502` [Devoto et al. 2024], `keyl2_max_502`, `streaming_502` [`D_retain === 0.0` floor]) + `4` zero-decode multi-window sweeps (`W in {8, 64}` unpooled & `k=5` pooled);
  - Exact algebraic telescoping (`D(snapkv_w32 - h2o) == [D(h2o_w32 - h2o)] + [D(snapkv_w32 - h2o_w32)]`, `max |err| <= 1e-12`);
  - Window-disjoint `inside_rec` (`96` queries/model, `64 < d_rec < 249`, `Hamming_window == 0`, `D_retain === 0` across all policies);
  - Per-policy `4`-policy Hook-vs-Native `eager` audit (`h2o_502`, `h2o_w32_502`, `snapkv_w32_502`, `tova_502`, incl. in-shard causal-masked `FP32`-attention eager check when native `FP16` overflows);
  - Clean two-sided `Holm(3)` (`H1_delta_retain_snapkv_minus_h2o`, `H2_delta_retain_keyl2min_minus_h2o`, `H3_delta_kl_inside_rec_snapkv_minus_h2o`).
- **Full Suite Integration (`22` Binary CI Gates, `Diff v2`, `HTML5 Atlas #9–#20`, `MCP 23 Instruments`, `29/29` Canonical Tests):**
  - Integrated `evict_policy_x_script_mri` across `ScanConfig`, `cli.py`, `fuse.py` (`evict_policy_x_script_conservation_pass`), `diff.py` (`EVICT_POLICY_SCRIPT_SENSITIVITY_DRIFT`), `atlas.py` (`#9–#20`), `quant_mri.py` (`max_evict_policy_snapkv_h2o_dret_abs` with `abs()` comparison), `mcp_server.py` (`23` instruments), `upcast_report_to_v126`, and `test_29_v1_2_6_evict_policy_x_script_and_telescoping`.

---

## [`1.2.5`] — 2026-12-24

**CERN Zenodo:** Concept DOI [`10.5281/zenodo.25320884`](https://doi.org/10.5281/zenodo.25320884) · Version DOI [`10.5281/zenodo.25618440`](https://doi.org/10.5281/zenodo.25618440) (`v1.2.5` minted & HTTP-200 verified; previous `v1.2.4`: [`10.5281/zenodo.25613752`](https://doi.org/10.5281/zenodo.25613752); standalone Preprint #19: [`10.5281/zenodo.25618457`](https://doi.org/10.5281/zenodo.25618457))

### Added (Preprint #19: `OMRI-SCRIPT-SALIENT-2X2` — `55` Python Modules, `22` Instrument Modules)
- **`omri/instruments/script_salient_mri.py` (`--script-salient-mri`, `--script-salient-jsonl`):** Pure-NumPy + lazy-PyTorch bidirectional `2x2` single-token script-switch salience crossover & Hook-vs-Native `eager` H2O fidelity tomography accompanying self-deposited **Preprint #19 (`OMRI-SCRIPT-SALIENT-2X2`)**:
  - **Visually non-homoglyph newline-isolated `n_tok == 1` pools** (`LATIN_NON_HOMOGLYPH`, `CYRILLIC_NON_HOMOGLYPH`, `CJK_NON_HOMOGLYPH`, excluding all `19` Latin/Cyrillic homoglyphs `A,B,C,E,H,I,K,M,O,P,T,X,Y,a,c,e,o,p,x,y`) verified **in situ** inside `":\n" + val + "\n"` across both contexts (`EN × RU`, `EN × ZH`) with SHA-256 pool verification hash (`verify_non_homoglyph_single_token_pools`);
  - **Balanced 4-shot ICL header** (`[Lat_d0, Nat_d0, Lat_d1, Nat_d1]` on disjoint demo keys `BETA-1..EPSILON-4`) enforcing exact **cross-script `Hamming == 1` and `dL == 0`** within each context language (`build_script_salient_2x2_items`, `build_script_salient_gate_items`);
  - **Prerequisite Hook-vs-Native `eager` H2O keep-set fidelity audit** (`compute_hook_vs_eager_h2o_fidelity`: `max_abs_score_diff`, `mean_rel_l1_score_diff`, `mean_keep_set_jaccard`, `value_tok_survival_agreement`, `median_boundary_margin_eager`, downstream `FP64 D_KL(Q_eager || Q_hook)`, and automatic native-`eager` fallback);
  - **Bidirectional `2x2` crossover & item-level OLS covariate residualization** (`compute_crossover_2x2_did`, `compute_ols_covariate_adjusted_crossover` controlling additive and multiplicative `context × (embed_l2_norm, key_proj_l0_norm, token_id_rank_norm)` interactions + shared `embed_l2_norm` overlap-matched sub-pools);
  - **Clean non-overlapping two-sided `Holm(3)`** (`analyze_script_salient_holm3`: `H1_D_retain_h2o502`, `H2_D_kl_h2o502`, `H3_D_kl_packed_int4` using real bit-packed `uint8` `PackedInt4LayerState` with `deduplicated_storage_nbytes` verification, exact `2^G` sign-flip, `Bonferroni(3)`, exact Wilcoxon, `10k BCa`, `G < 8` auto-downgrade) + `audit_custom_script_salient_jsonl` & live single-session `run_script_salient_mri_suite`.
- **Full Suite Integration (`21` Binary CI Gates, `Diff v2`, `HTML5 Atlas`, `OMRI-CI`, `MCP`):**
  - Integrated `script_salient_mri` across `omri/config.py`, `omri/cli.py` (`--script-salient-mri`, `--script-salient-jsonl`, `--mode merge`), `omri/report/fuse.py` (`21` binary CI gates incl. `script_salient_conservation_pass` + passport fields), `omri/report/diff.py` (`SCRIPT_SALIENT_EVICTION_DRIFT`), `omri/report/atlas.py` (`#9–#19`), `omri/instruments/quant_mri.py` (`min_script_salient_hook_jaccard`), `omri/mcp_server.py` (`22` instruments), and `omri/core/cache_adapter.py` (`self_attention` + nested `language_model` inspection).
- **Upcaster & Canonical Test Suite (`28/28 OK` / `77/77` Full Repo):** Promoted `upcast_report_to_v125` to primary upcaster (retaining `v124..v106` aliases) and added `test_28_v1_2_5_script_salient_2x2_and_hook_fidelity`.

---

## [`1.2.4`] — 2026-12-24

**CERN Zenodo:** Concept DOI [`10.5281/zenodo.25320884`](https://doi.org/10.5281/zenodo.25320884) · Version DOI [`10.5281/zenodo.25613752`](https://doi.org/10.5281/zenodo.25613752) (`v1.2.4` minted & HTTP-200 verified; previous `v1.2.3`: [`10.5281/zenodo.25592679`](https://doi.org/10.5281/zenodo.25592679); standalone Preprint #18 `v2`: [`10.5281/zenodo.25613791`](https://doi.org/10.5281/zenodo.25613791))

### Fixed & Upgraded (End-to-End `v0.1.0–v1.2.4` Suite Audit & Preprint #18 `v2` Recalculation — `54` Python Modules)
- **Multilingual Non-ASCII Tokenizer Integrity Guard & `deepseek_7b` Recalculation (Preprint #18 `v2`):**
  - Added `verify_multilingual_tokenizer_integrity` in `omri/instruments/multilingual_mri.py` (checking 5-language `EN/RU/ZH/DE/FR` non-ASCII/diacritic encode non-stripping and decode roundtrip before running cross-lingual evaluations) and fixed `build_native_script_control_items` `eff_d_off` clamping under tight `target_len`.
  - Detected and eliminated silent non-ASCII stripping in `transformers 5.20.2` `LlamaTokenizerFast` on ByteLevel BPE `deepseek-ai/deepseek-llm-7b-chat` by falling back to `tokenizers.Tokenizer.from_file(tokenizer.json)` (`0` pip changes, preserving the exact shared `pip_freeze_sha256` across all `19` Colab `Tesla T4 sm_75` shards) and recalculated Preprint #18 (`OMRI-MULTILINGUAL` `v2`).
- **Live Single-Session Execution Across All `21` Instrument Modules (`#9–#18` Integration):**
  - Upgraded `run_quant_v2_mri_suite` (live 2-player Shapley `seq_mixer` vs `channel_mixer` operator decomposition with `max_restore_drift == 0.0`, greedy FP16 budget selector, and `gold - rival` margin/hazard/ECE-10), `run_kv_confirm_7b_mri_suite` (live 2-stage Template B `Q00` vs `Q10` suffix KL), `run_evict_retention_mri_suite` (`_reduce_attention_tensor_to_1d_h2o` supporting both 4D `[1, H, T, T]` and 3D `[B*H, T, T]` `BLOOM` tensors + live `h2o_50` vs `h2o_75` cliff `DiD`), `run_isolated_recent_mri_suite` (live `eager` H2O scores + 4-arm `A00/A10/A01/A11` disjoint `2x2` suffix KL), and `run_multilingual_mri_suite` (live 5-language `h2o`/`streaming`/`kivi_int4` KL & retention tomography), plus `0-KV` SSM (`Mamba-2`) guards across all attention-based suites.
- **Unified Synthesis, `Diff v2`, `HTML5 Atlas`, `CLI`, `MCP` & `crates.io` Fixes:**
  - Integrated `#9–#18` sub-reports into `ScanConfig` (`to_public_dict()` path sanitization), `synthesize_unified_omri_report` (`unified_physical_passport` + `binary_ci_gates`), `Diff v2` regression detectors (`MULTITURN_STALE_ECHO_INFLATION`, `ABSTENTION_CALIBRATION_COLLAPSE`, `KV_CACHE_QUANT_FRACTURE_SPIKE`, `MULTILINGUAL_EVICTION_REGRESSION`), `HTML5 Atlas` Section 8, `--quant-v2` CLI flag, `--mode merge`, `evaluate_omri_ci_policy_gate`, and `omri_version_info` (`21` instruments + `"arkon_pure_o1"` in `omri_compile_transplant_plan`).
  - Fixed `crates.io` `open-llm-mri` binary/lib collision (`[lib] name = "open_llm_mri"`, `[[bin]] name = "open-llm-mri"`, eliminating collision when co-installed with `omri`).
- **Upcaster & Canonical Test Suite (`27/27 OK` / `75/75` Full Repo):** Promoted `upcast_report_to_v124` to primary upcaster (retaining `v123..v106` aliases) and added `test_27_v1_2_4_audit_fixes_full_integration`.

---

## [`1.2.3`] — 2026-12-24

**CERN Zenodo:** Concept DOI [`10.5281/zenodo.25320884`](https://doi.org/10.5281/zenodo.25320884) · Version DOI [`10.5281/zenodo.25592679`](https://doi.org/10.5281/zenodo.25592679) (`v1.2.3` minted & HTTP-200 verified; previous `v1.2.2`: [`10.5281/zenodo.25584617`](https://doi.org/10.5281/zenodo.25584617))

### Added (Preprint #18: `OMRI-MULTILINGUAL` — `54` Python Modules)
- **`omri/instruments/multilingual_mri.py` (`--multilingual-mri`, `--multilingual-jsonl`):** Cross-lingual (`EN/RU/ZH/DE/FR`) KV-cache eviction, `KIVI-INT4` quantization, and tokenizer-fertility tomography separating: (a) **Regime A** token-matched conditional geometry (`T=1536, K=502 [32.68%: S=4, R=249, A=249], d_mid in {550, 650, 820} > 498` + `inside_rec d=100`), (b) **Regime B** parallel semantic corpus (`B1` fixed `K=round(0.33*T_EN)` vs `B2` proportional `K=round(0.33*T_L)`), and (c) mandatory **`EN_len_matched`** control yielding `Phi_total(L) = Lambda_len(L) + R_B(L)`. In-situ verified non-lexical ASCII single-token codes after `": "` across all 5 languages (+ secondary native-script multi-token teacher-forced `ΔNLL`), per-layer `fact_span` & `value_token` overlap + H2O rank telemetry, and clean two-sided per-contrast `Holm(3)`.
- **Upcaster & Suite (`26/26`):** Promoted `upcast_report_to_v123` to primary upcaster (retaining `v122..v106` aliases) and added `test_26_paper18_multilingual_in_situ_fertility_and_holm3`.

---

## [`1.2.2`] — 2026-12-23

**CERN Zenodo:** Concept DOI [`10.5281/zenodo.25320884`](https://doi.org/10.5281/zenodo.25320884) · Version DOI [`10.5281/zenodo.25584617`](https://doi.org/10.5281/zenodo.25584617) (`v1.2.2` minted & HTTP-200 verified; previous `v1.2.1`: [`10.5281/zenodo.25572410`](https://doi.org/10.5281/zenodo.25572410))

### Added (Preprint #17: `OMRI-ISOLATED-RECENT-SWEEP` — `53` Python Modules)
- **`omri/instruments/isolated_recent_mri.py` (`--isolated-recent-mri`, `--isolated-recent-jsonl`):** Exact pairwise-disjoint common-support `2x2` KV-cache eviction decomposition (`P = S(4) U R50(249) U B(124) U U_comp`, static H2O scored strictly on `U_comp`, arms `A00=502 / A10=626 / A01=378 / A11=502 [=frozen h2o_75_std]`), capacity-matched random placebos (`placebo_+124`, `placebo_-124`), bridge `h2o_50_std` (`|I_attn50_std ∩ B|` overlap tracking), 4-shot ICL `build_band_fact_items` (with demo-word exclusion), raw paired `FP64 ΔKL_full` (no epsilon) `analyze_isolated_recent_holm3` (`Bonferroni(3)` alongside, exact `2^G` sign-flip, Wilcoxon, `10k BCa`, `G < 8` auto-downgrade), and `audit_custom_isolated_recent_jsonl`.
- **Upcaster & Suite (`25/25`):** Promoted `upcast_report_to_v122` to primary upcaster (retaining `v121..v106` aliases) and added `test_25_paper17_isolated_recent_disjoint_2x2_and_holm3`.

---

## [`1.2.1`] — 2026-12-23

**CERN Zenodo:** Concept DOI [`10.5281/zenodo.25320884`](https://doi.org/10.5281/zenodo.25320884) · Version DOI [`10.5281/zenodo.25572410`](https://doi.org/10.5281/zenodo.25572410) (`v1.2.1` minted & HTTP-200 verified; previous `v1.2.0`: [`10.5281/zenodo.25550992`](https://doi.org/10.5281/zenodo.25550992))

### Added (Preprint #16: `OMRI-KVCACHE-PACKED-INT4` — `52` Python Modules)
- **`omri/instruments/kv_packed_int4_mri.py`:** Real bit-packed `uint8` (`2 x 4-bit` nibbles/byte) `INT4` KV-cache engine (`PackedInt4LayerState`, `pack_tensor_int4_uint8`, `unpack_tensor_int4_eager`, optional `@triton.jit` fused `unpack_tensor_int4_triton`, `fake_qdq_from_pack_params`, `deduplicated_storage_nbytes` via `untyped_storage().data_ptr()`, `compute_packed_int4_analytical_bytes` supporting non-divisible `head_dim=80`, `verify_packed_int4_roundtrip_boundaries`, and clean `Holm(3)` analyzer `analyze_packed_int4_holm3` with `family_id`-sorted deterministic BCa CIs and `G < 8` auto-downgrade).
- **Upcaster & Suite (`24/24`):** Promoted `upcast_report_to_v121` to primary upcaster (retaining `v120..v106` aliases) and added `test_24_paper16_packed_int4_bit_exact_and_holm3`.

---

## [`1.2.0`] — 2026-12-23

**CERN Zenodo:** Concept DOI [`10.5281/zenodo.25320884`](https://doi.org/10.5281/zenodo.25320884) · Version DOI [`10.5281/zenodo.25550992`](https://doi.org/10.5281/zenodo.25550992) (`v1.2.0` minted & HTTP-200 verified; previous `v1.1.9`: [`10.5281/zenodo.25509404`](https://doi.org/10.5281/zenodo.25509404))

### Added (Preprint #15: `OMRI-EVICT-RETENTION-LOG` — `51` Python Modules)
- **`omri/instruments/evict_retention_mri.py` (`--evict-retention-mri`, `--evict-retention-jsonl`):** Pure-NumPy + lazy-PyTorch causal KV-cache eviction retention tomography & long-context `K`-axis scaling suite accompanying self-deposited **Preprint #15 (`OMRI-EVICT-RETENTION-LOG`)**:
  - **Exact policy-buffer split** (`compute_policy_buffer_split`): `streaming`, `h2o_50`, `h2o_75`, `snapkv_50`, `snapkv_75`, and `h2o_matched_recent` at fixed total capacity `keep_tokens` (`4+249+249=502` vs `4+373+125=502` at `T=1536`);
  - **`Q`-blocked exact `FP32` causal attention scorer** (`compute_qblocked_h2o_and_snapkv_scores`): zero `[H_q, T, T]` materialization, supports GQA, sliding-window masks, and logit softcapping (`Gemma-2`/`Gemma-3` `50.0 * tanh(s / 50.0)`), verified `100%` top-k match vs dense `eager`;
  - **Exact provenance & per-layer fact-retention telemetry** (`compute_eviction_keep_with_provenance`, `compute_fact_retention_telemetry`): conserves `sink + recent + attn_selected + outside_swa + evicted == fact_total_count` across every layer;
  - **Fixed-`T` causal cliff offset generator** (`build_retention_cliff_offset_items`): pure Template A (`Hamming==1, dL==0`) straddling `r_50=249` and `r_75=373` (`inside_50`, `between_50_75`, `outside_75`) + clean **non-inflated `Holm(2)`** confirmatory analyzer (`analyze_evict_retention_holm2`, `Bonferroni(2)` alongside, `ols_slope_log2_t`, `G >= 8` downgrade rule).
- **Fixed:** `omri/core/cache_adapter.py:81` now excludes `"linear"` tokens from `infer_configured_attention_layer_indices`, natively identifying `transformers 5.20.2` `layer_types=['linear_attention']*64` (`mamba2-2.7b-hf`) as `0-KV`.
- **Upcaster & Suite (`23/23`):** Promoted `upcast_report_to_v120` to primary upcaster (retaining `v119..v106` aliases) and added `test_23_paper15_evict_retention_qblock_and_linear_fix`.

---

## [`1.1.9`] — 2026-12-21

**CERN Zenodo:** Concept DOI [`10.5281/zenodo.25320884`](https://doi.org/10.5281/zenodo.25320884) · Version DOI [`10.5281/zenodo.25509404`](https://doi.org/10.5281/zenodo.25509404) (`v1.1.9` minted & HTTP-200 verified; previous `v1.1.8`: [`10.5281/zenodo.25487056`](https://doi.org/10.5281/zenodo.25487056))

### Added (Preprint #14: `OMRI-KVCACHE-CONFIRM-7B` — `50` Python Modules)
- **`omri/instruments/kv_confirm_7b_mri.py` (`--kv-confirm-mri`, `--kv-confirm-jsonl`):** Pure-NumPy confirmatory `2.57B–8.83B` upgrade accompanying self-deposited **Preprint #14 (`OMRI-KVCACHE-CONFIRM-7B`)**:
  - **Layer-residency-aware analytical packed-byte budget matching** (`compute_physical_per_layer_byte_budget`, `build_model_physical_byte_plan`): computes packed-byte budgets per KV layer from live cached length `L_live(l)` (`1023 = SWA - 1` on sliding layers vs `1536` on full layers), eliminating the `1.82x`/`2.14x` analytical headroom confound on SWA architectures (`gemma-3-4b-it`, `SWA=1024`, `bfloat16`);
  - **Device-safe multi-GPU QDQ wrapper** (`apply_single_axis_kv_qdq_device_safe`) asserting strict per-layer device & dtype invariance across `device_map="auto"` (`2x Tesla T4 30 GiB`);
  - **Template B — Chronological multi-turn `UPDATE` overwrite** (`build_kv_chronological_update_items`, `dL==0`, exact `Counter` multiset equality, balanced `Hamming==2` swap of `V_old <-> V_new`);
  - **Confirmatory `Holm(3)` log-ratio suite** (`analyze_kv_confirm_7b_holm3`: `H1 Q10/Q00` at `T=1536 LATE`, `H2 H2O/Q00` at `T=512 LATE`, `H3 SnapKV/Q00` at `T=1536 EARLY`, exact `2^G` sign-flip, `G=7` minimal rejectable / `G>=8` powered tiers, pure-NumPy exact paired Wilcoxon signed-rank `compute_exact_wilcoxon_signed_rank_p`, deterministic `10,000`-resample BCa bootstrap `compute_bca_bootstrap_ci95`, and dual-criterion intersection-union `TOST`).
- **Upcaster & Suite (`22/22`):** Added `upcast_report_to_v119` (retaining `v118..v106/v120` aliases) and `test_22_paper14_kv_confirm_7b_physical_swa_and_holm3`.

---

## [`1.1.8`] — 2026-12-21

**CERN Zenodo:** Concept DOI [`10.5281/zenodo.25320884`](https://doi.org/10.5281/zenodo.25320884) · Version DOI [`10.5281/zenodo.25487056`](https://doi.org/10.5281/zenodo.25487056) (`v1.1.8` minted & HTTP-200 verified; previous `v1.1.7`: [`10.5281/zenodo.25478027`](https://doi.org/10.5281/zenodo.25478027))

### Added (Preprint #13: `OMRI-KVCACHE-COMPETENT-2K` — `49` Python Modules)
- **`omri/instruments/kv_competent_mri.py` (`--kv-competent-mri`, `--kv-competent-jsonl`):** Pure-NumPy single-axis KV-axis factorial & matched-byte eviction tomography suite accompanying self-deposited **Preprint #13 (`OMRI-KVCACHE-COMPETENT-2K`)**:
  - Balanced 4-shot two-record active-selector revision generator (`build_kv_competent_items`, `Hamming == 1`, `dL == 0`, diverse neutral archival log filler, disjoint `gate` / `eval` splits, `T_short=512 LATE`, `T_long=1536 LATE`, `T_long=1536 EARLY` SWA-boundary probe);
  - Complete `2x2` single-axis KV-quantization factorial (`apply_single_axis_kv_qdq`: `Q00 KIVI`, `Q10 K_tok+V_tok`, `Q01 K_ch+V_ch`, `Q11 K_tok+V_ch`) plus bitwise-untouched `k_only` / `v_only` native-partner controls;
  - Exact matched-byte eviction parity (`compute_matched_byte_eviction_keep_len` vs `compute_kivi_exact_byte_budget`: payload + FP16 scale/ZP metadata + residual tail `r_keep`) for `StreamingLLM`, `H2O`, and `SnapKV` (`compute_eviction_keep_indices`, prohibiting silent SDPA `attentions=None` fallbacks);
  - Confirmatory `Holm(3)` (exact 2-sided `2^G` magnitude-weighted sign-flip with automatic `<7`-lineage downgrade), intersection-union `TOST` equivalence (`±0.10 nats`, `±3.0 pp`, `90%` paired CIs), clean ordinary lineage `LOFO-CV` (`lambda = 1.0`, dropping vacuous `n_cal=5` conformal claims), `run_kv_competent_mri_suite`, and `audit_custom_kv_competent_jsonl`.
- **Upcaster, Test Alias & Suite (`21/21`):**
  - Added `upcast_report_to_v118` (retaining `v117..v106/v120` backward-compatible aliases) and wired `--kv-competent-mri` / `--kv-competent-jsonl` into `omri/cli.py`.
  - Added canonical test-suite alias `tests/test_omri_suite.py` (pointing to `tests/test_omri_v1_0_6.py`, expanded to **`21/21 OK`** via `test_21_paper13_kv_competent_single_axis_and_eviction`) and updated CI workflow to invoke `tests/test_omri_suite.py`.

---

## [`1.1.7`] — 2026-12-21

**CERN Zenodo:** Concept DOI [`10.5281/zenodo.25320884`](https://doi.org/10.5281/zenodo.25320884) · Version DOI [`10.5281/zenodo.25478027`](https://doi.org/10.5281/zenodo.25478027) (`v1.1.7` minted & HTTP-200 verified; previous `v1.1.6`: [`10.5281/zenodo.25473508`](https://doi.org/10.5281/zenodo.25473508))

### Added (Preprint #12: `OMRI-KVCACHE-FRACTURE` — `48` Python Modules)
- **`omri/instruments/kv_fracture_mri.py` (`--kv-fracture-mri`, `--kv-fracture-jsonl`):** Pure-NumPy live KV-cache vs weight quantization tomography suite accompanying self-deposited **Preprint #12 (`OMRI-KVCACHE-FRACTURE`)** across `19` open-weight models / `G = 15` disjoint families (`24,332` deterministic `Tesla T4` evaluations):
  - `decompose_kv_fracture_subspace_kl` (exact `FP64` `V_updated u V_stale u V_other` Kullback-Cover-Thomas chain-rule partition, max error `<= 7.105e-15` nats);
  - `compute_kivi_quantized_prefix_len` & `verify_kivi_fact_flush_invariant` (verifying every evaluation fact sits inside the quantized prefix region for `KIVI` per-channel `K` / per-token `V`, zero padding, `SWA` residency checks, and pure-`O(1)` no-op cache invariance);
  - Symmetric 2-record `Hamming == 1`, `dL == 0` selector pairs sharing quantized prefix caches, `apply_kivi_or_wrong_axis_to_tensors` (`KIVI-INT8/INT4/INT2` and wrong-axis `INT4`), `analyze_kv_fracture_yates_2x2x2_stratum` (exact `2^G` sign-flip & Student-`t` Yates ANOVA with side-by-side Holm corrections);
  - `evaluate_kv_fracture_lofo_nested_conformal` (nested family-held-out Ridge with finite-sample split-conformal coverage & `is_vacuous_infinite_bound` flag), `run_kv_fracture_mri_suite`, and `audit_custom_kv_fracture_jsonl`.
- **Upcaster, Hygiene & Tests:**
  - Added `upcast_report_to_v117` (retaining aliases `v116`, `v115`, `v114`, `v113`, `v112`, `v111`, `v110`, `v106`, `v120`).
  - Added opt-in `YATES_ABSTENTION_GENERIC_FACTOR_NAMES` and optional `precision_eval_key` / `precision_ref_key` / `factor_names` kwargs in `omri/instruments/abstention_mri.py` (preserving `v1.1.6` defaults unchanged).
  - Wired `--kv-fracture-mri` / `--kv-fracture-jsonl` into `omri/cli.py` with `cache_position` signature check and refreshed `omri/report/fuse.py` docstring.
  - Expanded deterministic verification suite `tests/test_omri_v1_0_6.py` from `19/19` to **`20/20`** (`test_20_paper12_kv_fracture_mri_and_flush_invariant`).

---

## [`1.1.6`] — 2026-12-21

**CERN Zenodo:** Concept DOI [`10.5281/zenodo.25320884`](https://doi.org/10.5281/zenodo.25320884) · Version DOI [`10.5281/zenodo.25473508`](https://doi.org/10.5281/zenodo.25473508) (`v1.1.6` minted & HTTP-200 verified; previous `v1.1.5`: [`10.5281/zenodo.25438902`](https://doi.org/10.5281/zenodo.25438902))

### Added (Preprint #11: `OMRI-ABSTENTION` — `47` Python Modules)
- **`omri/instruments/abstention_mri.py` (`--abstention-mri`, `--abstention-jsonl`):** Pure-NumPy logit-level epistemic self-knowledge & unanswerable-slot calibration tomography suite accompanying self-deposited **Preprint #11 (`OMRI-ABSTENTION`)** across `19` open-weight models / `G = 15` disjoint families:
  - `decompose_abstention_subspace_kl` (exact `FP64` `V_abstain u V_answer u V_other` Kullback-Cover-Thomas chain-rule partition, zero top-k truncation / epsilon smoothing);
  - `build_abstention_yates_items` (structurally `dL == 0`, `Hamming == 1` `present <-> absent` query-key swap & exact token-multiset `Forward <-> Reversed` ledger permutation, zero padding, strictly disjoint `cal` / `eval` key pools);
  - `compute_exact_auroc` (exact Wilcoxon-Mann-Whitney with `0.5` tie handling), `compute_binary_ece_brier`, `score_abstention_logits_against_ref` (exact `k/N` counts, unrestricted full-vocab outcomes, paired `present <-> absent` patch KL);
  - `evaluate_abstention_lofo_nested_conformal` (true nested family-held-out split-conformal calibration: `n_fit_inner = 5`, `n_cal_inner = 9`, zero outer-test leakage into Ridge weights or `q_hat`), `analyze_abstention_yates_2x2x2_cohort`, and `audit_custom_abstention_jsonl`.
- **Upcaster, Docstrings & Tests:**
  - Added `upcast_report_to_v116` (retaining aliases `v115`, `v114`, `v113`, `v112`, `v111`, `v110`, `v106`, `v120`).
  - Updated `omri/instruments/multiturn_mri.py` docstrings to match the `v1.1.5` Archival Methods Erratum and refreshed `omri/report/fuse.py` docstring.
  - Expanded deterministic verification suite `tests/test_omri_v1_0_6.py` from `18/18` to **`19/19`** (`test_19_paper11_abstention_mri_and_nested_conformal`).

---

## [`1.1.5`] — 2026-12-20

**CERN Zenodo:** Concept DOI [`10.5281/zenodo.25320884`](https://doi.org/10.5281/zenodo.25320884) · Version DOI [`10.5281/zenodo.25438902`](https://doi.org/10.5281/zenodo.25438902) (`v1.1.5` minted & HTTP-200 verified; previous `v1.1.4`: [`10.5281/zenodo.25433861`](https://doi.org/10.5281/zenodo.25433861))

### Added (Preprint #10: `OMRI-MULTITURN` — `46` Python Modules)
- **`omri/instruments/multiturn_mri.py` (`--multiturn-mri`, `--multiturn-jsonl`):** Pure-NumPy multi-turn dialogue-state revision & stale-echo tomography suite accompanying self-deposited **Preprint #10 (`OMRI-MULTITURN`)** across `19` open-weight models / `G = 15` disjoint families (`19,608` deterministic `Tesla T4` evaluations):
  - `decompose_multiturn_subspace_kl` (exact `FP64` `V_stale u V_updated u V_other` Kullback-Cover-Thomas chain-rule partition, max error `<= 5.329e-15` nats);
  - Dual token-exact `Hamming == 1` counterfactual patches (`Y -> Z` update revision & `X -> X'` stale echo), left-padded `2^3` Yates factorial cube (`0.0%` within-tokenizer spread), `uncontested_1slot_binding` competence control (`100.0%` on `19/19`), fixed-length `short_lag`/`long_lag` sweep (`15/15 > 0` lag-induced stale echo);
  - `evaluate_multiturn_lomo_lofo_cv` (`LOFO-CV` Ridge vs `B0..B5` under `Joint Holm(12)`) & `audit_custom_multiturn_jsonl`.
- **Preprint #10 Manuscript & Empirical Dataset:** Added `docs/OMRI_MULTITURN_Paper10_Dialogue_State_Revision_and_Stale_Echo_Tomography.md`, `paper/omri_multiturn_state_revision_and_stale_echo.tex`, typeset A4 PDF, executable harness scripts (`benchmarks/scripts/188_run_paper10_multiturn_mri_t4.py`, `188b_enrich_paper10_audit_blocks.py`), and `benchmarks/results/omri_paper10_multiturn_mri_empirical.json` (including upfront Class III negative findings: `Module B` `NF4 - FP16` null `p_Holm4 = 1.0` with `+29.17 pp` to `-27.08 pp` individual paradox, `LOFO-CV` `4/12` on `stale_S` / `0/12` on `Acc%` / `B4` stale-echo dominance, `B3` degeneracy, and `n = 2` pure-`O(1)` caveat).

### Fixed, Changed & Tested
- `omri/instruments/kv_mri.py`: switched `pa_kw["past_key_values"]` to `pa_kw[preferred_cache_kwarg(model)]`, silencing the remaining `v1.1.4` `transformers` deprecation warning.
- `omri/instruments/quant_v2.py`: Round-2 `P2` input validation (`1D`/finite/`n_bins >= 1`/shape guards), dynamic `ece_{n_bins}bin` key, and updated greedy selector docstring.
- Added `upcast_report_to_v115` (retaining aliases `v114`, `v113`, `v112`, `v111`, `v110`, `v106`, `v120`).
- Expanded deterministic verification suite `tests/test_omri_v1_0_6.py` from `17/17` to **`18/18`** (`test_18_paper10_multiturn_state_revision_and_v115_fixes`).

---

## [`1.1.4`] — 2026-12-19

**CERN Zenodo:** Concept DOI [`10.5281/zenodo.25320884`](https://doi.org/10.5281/zenodo.25320884) · Version DOI [`10.5281/zenodo.25433861`](https://doi.org/10.5281/zenodo.25433861) (`v1.1.4` minted & HTTP-200 verified; previous `v1.1.3`: [`10.5281/zenodo.25428441`](https://doi.org/10.5281/zenodo.25428441))

### Added (Preprint #9: `OMRI-QUANT v2` — `45` Python Modules)
- **`omri/instruments/quant_v2.py`:** Pure-NumPy extensions accompanying self-deposited **Preprint #9 (`OMRI-QUANT v2`)** across `19` open-weight models / `G = 15` disjoint families (`34,784` deterministic `Tesla T4` evaluations):
  - `compute_two_player_shapley_operator_decomposition` (exact `phi_attn + phi_ffn == F_full` conservation `<= 5.551e-17` across `550` decoder layers);
  - `select_operator_exact_byte_budget_fp16` (deterministic greedy density selector within one model-wide FP16 parameter ceiling using per-layer reference accounting; beats whole-layer `Top-25%` on `13/15` lineages in `CE` and `11/15` better / `4/15` ties / `0/15` worse in Top-1 accuracy, `+11.02 pp`);
  - `compute_margin_calibration_diagnostics` (`gold - rival` logit-margin collapse, fragile `(0, 1.5]` flip-hazard buckets, `Brier`, `10-bin ECE`).
- **Preprint #9 Manuscript & Empirical Dataset:** Added `docs/OMRI_QUANT_v2_Paper9_Operator_Shapley_Real_Kernels_and_Margin_Tomography.md`, `paper/omri_quant_v2_operator_shapley_real_kernels_and_margins.tex`, typeset A4 PDF, executable harness scripts (`benchmarks/scripts/183*.py`), and `benchmarks/results/omri_paper9_quant_mri_v2_empirical.json` (including upfront Class III negative findings: `OpShap vs OpSolo` null `p_Holm6 = 0.456299`, real CUDA `LLM.int8()` vs naive `w8_per_channel` `KL` `rho = 0.2157` / `26.18x` pre-rounding, and `G = 14` sensitivity excluding weight-tied `Zamba2-1.2B`).

### Changed & Tested
- Added `upcast_report_to_v114` (retaining aliases `v113`, `v112`, `v111`, `v110`, `v106`, `v120`).
- Expanded deterministic verification suite `tests/test_omri_v1_0_6.py` from `16/16` to **`17/17`** (`test_17_paper9_quant_v2_shapley_knapsack_and_margins`).

---

## [`1.1.3`] — 2026-12-19

**CERN Zenodo:** Concept DOI [`10.5281/zenodo.25320884`](https://doi.org/10.5281/zenodo.25320884) · Version DOI [`10.5281/zenodo.25428441`](https://doi.org/10.5281/zenodo.25428441) (`v1.1.3` minted & HTTP-200 verified; previous `v1.1.2`: [`10.5281/zenodo.25427152`](https://doi.org/10.5281/zenodo.25427152))

### Added (Full Suite Consolidation — Zero External Runtime Dependencies)
- **`omri/instruments/forensics.py` (`--mode forensics`):** Blind checkpoint customs X-ray (`F1–F6`: Shannon white-noise causality & future-token leak probe, cloned/hollow layer detector, Franken-merge seam detector, rank-1 edit/trojan spike detector, `NaN/Inf/zero` tensor sanity, claimed-context vs `8-Key Passkey` audit).
- **`omri/recipes/auto_slim.py` (`--mode slim`):** Stratified per-layer KV & weight compression planner with `Focused-Contest Token-Difficulty KL`, `Dense-Expert Hessian`, and `Worst-Class Exact-Byte Knapsack` (`MIT`-attributed `LookAtMyQuant` formulation), plus `llama.cpp` and `vLLM` exports.
- **`omri/recipes/transplant.py` (`--mode transplant`):** Vendor-neutral 3-Wave `Attention -> O(1) Matrix-Recurrent` graft blueprint planner with Harmonic Octave timescale banding (`tau_1 << tau_2 << tau_3`, infra-slow `w_upper_clamp = -ln(1024)`).
- **`omri/report/atlas_multi.py` (`--mode atlas-multi`):** 6-axis multi-model `OMRI Honest Model Atlas` (`Universal Balanced`, `Edge 8 GiB @ 32K`, `Server 80 GiB B=16 @ 128K`) with JSON, Markdown, and zero-CDN offline HTML output.
- **`omri/report/formatters.py` (`--format json|sarif|md`) & `action.yml`:** Valid **`SARIF 2.1.0`** output for GitHub Code Scanning, GFM Markdown PR summaries, and reusable GitHub Composite Action (`uses: a-rk-on/omri@v1.1.3`).
- **`omri/mcp_server.py` (`omri --mode mcp`):** Zero-dependency JSON-RPC 2.0 `stdio` MCP server exposing 7 OMRI tools (`omri_version_info`, `omri_check_policy`, `omri_diff_reports`, `omri_forensics_audit`, `omri_compile_slim_plan`, `omri_compile_transplant_plan`, `omri_build_multi_atlas`).
- **Forward-compatible cache dispatcher (`omri/core/cache_call.py`):** Auto-dispatches `cache=` (`transformers >= 5.40`) vs `past_key_values=` (older releases / mocks), silencing deprecation warnings across `session.py`, `kv_mri.py`, `rope_repair.py`, and `verify_slim.py`.
- **Clean Zenodo snapshot:** Captures the `4/4` green Python `3.10/3.12/3.13` + Rust CI workflow (`v.value` PEP-701 AST fix) and verified replication notebooks in one immutable archive.

### Changed & Tested
- Added `upcast_report_to_v113` (retaining aliases `v112`, `v111`, `v110`, `v106`, `v120`).
- Expanded deterministic verification suite `tests/test_omri_v1_0_6.py` from `13/13` to **`16/16`** (`test_14`, `test_15`, `test_16`).

---

## [`1.1.2`] — 2026-12-19

**CERN Zenodo:** Concept DOI [`10.5281/zenodo.25320884`](https://doi.org/10.5281/zenodo.25320884) · Version DOI [`10.5281/zenodo.25427152`](https://doi.org/10.5281/zenodo.25427152) (`v1.1.2` minted & HTTP-200 verified; previous `v1.1.1`: [`10.5281/zenodo.25387173`](https://doi.org/10.5281/zenodo.25387173))

### Fixed & Polished
- **Single-source version stamping:** Replaced hardcoded `"instrument_version": "1.1.0"` / `"1.1.1"` literals inside `omri/instruments/{agent_mri,cot_mri,rag_kag_mri,quant_mri}.py` with `omri._version.__version__` (`"1.1.2"`).
- **Schema upcaster & docstring hygiene:** Added `upcast_report_to_v112` (retaining backward-compatible aliases `upcast_report_to_v111`, `upcast_report_to_v110`, `upcast_report_to_v106`, and `upcast_report_to_v120`), refreshed stale `v1.0.6`/`v1.1.0` docstrings across `omri/`, and preserved `"schema": "omri.deployable_kv_patch.v1.0.6"` in `omri/recipes/rope_repair.py` for patch compatibility.
- **Accurate module inventory:** Updated documentation to reflect all `37` Python modules in `omri/` (`8` diagnostic instruments).

### Added (Ecosystem, CI & Reproducibility)
- **Automated Push/PR CI (`.github/workflows/ci.yml`):** Matrix testing on Python `3.10`, `3.12`, and `3.13` (`unittest`, PEP-701 f-string AST check, wheel/sdist build, isolated `cwd="/"` CLI `--version` and `--mode check` smoke), plus Rust `cargo check` and `cargo test`.
- **Community & Security Files:** Added `CHANGELOG.md`, `CONTRIBUTING.md`, `SECURITY.md`, minimal non-root `Dockerfile` (`python:3.12-slim`), and `examples/ci_policy_example.json`.
- **New `v1.1.2` 1-Click 8-Instrument Replication Notebook:** Added `notebooks/OMRI_v1_1_2_1Click_8Instrument_Replication.ipynb` installing strictly from official PyPI (`pip install "omri[scan]==1.1.2"`) and verifying all 8 instruments plus `omri --mode check` exit codes `0` and `2` on `Tesla T4` (retaining `OMRI_v1_0_6_1Click_ThirdParty_Replication.ipynb` untouched for historical Preprints `#1/#2` reproducibility).

---

## [`1.1.1`] — 2026-12-18

**CERN Zenodo Version DOI:** [`10.5281/zenodo.25387173`](https://doi.org/10.5281/zenodo.25387173)

- Integrated **Preprint #6 (`OMRI-COT`)**, **Preprint #7 (`OMRI-AGENT`)**, and **Preprint #8 (`OMRI-QUANT` & `OMRI-CI`)** into the unified 8-instrument suite (`--cot-mri`, `--cot-jsonl`, `--agent-mri`, `--agent-jsonl`, `--quant-mri`, `--quant-scheme`, `--mode check`).
- Exact rational recovery ratios (`k_correct / n_trials`), strict `target_quant_candidate` lookup, and `drop_u <= 1e-9` guard inside `evaluate_omri_ci_policy_gate`.
- Fixed `SplitRegistry.audit_certificate()` for small `n_kv_probes` (`n_kv_probes` field + `kv_eval_off >= 32` floor) with regression test.
- Verified `13/13` unit tests and `10/10` binary CI gates on clean-room `NVIDIA Tesla T4`.

---

## [`1.1.0`] — 2026-12-17

**CERN Zenodo Version DOI:** [`10.5281/zenodo.25372912`](https://doi.org/10.5281/zenodo.25372912)

- Integrated **Preprint #3 (`OMRI-TK`)**, **Preprint #4 (`OMRI-FA`)**, and **Preprint #5 (`OMRI-RK`)** (`--task-kernel`, `--rag-kag-mri`, `--rag-jsonl`).
- Added `ModelSession.forward_prompts_last_logits_lmin` bit-exact zero-padding batched prefill accelerator (`7.30x` speedup on `Tesla T4`).
- Extended `HTML5/SVG` Atlas renderer and `Diff v2` regression detectors for `RAG/KAG`.

---

## [`1.0.6`] — 2026-12-16

**CERN Zenodo Version DOI:** [`10.5281/zenodo.25330409`](https://doi.org/10.5281/zenodo.25330409)

- Refactored modular `omri/` package (`ModelSession`, universal `CacheAdapter`, `VerifiedSnapshot`, zero-cost `b_K`/`k_norm gamma` repairs, Lagrangian Pareto KV allocator, `Split-Conformal`, offline `HTML5/SVG` Atlas, `Diff v2`).
- Added `notebooks/OMRI_v1_0_6_1Click_ThirdParty_Replication.ipynb` verified end-to-end on `Tesla T4`.

---

## [`1.0.5`] — 2026-12-15

**CERN Zenodo Version DOI:** [`10.5281/zenodo.25320885`](https://doi.org/10.5281/zenodo.25320885)

- Initial public archival snapshot accompanying self-deposited **Preprint #1 (`OMRI` Levels `1–5`)** ([`10.5281/zenodo.25321036`](https://doi.org/10.5281/zenodo.25321036)) and **Preprint #2 (`OMRI-KV` Levels `KV-0..KV-3`)** ([`10.5281/zenodo.25321394`](https://doi.org/10.5281/zenodo.25321394)).

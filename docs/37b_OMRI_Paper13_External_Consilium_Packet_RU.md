# Внешний пакет аудита Консилиума — OMRI Preprint #13 (`OMRI-KVCACHE-COMPETENT-2K`, `OMRI v1.1.8`)

> **`Science ≈ Result(Criticism) | Honesty, Reproducibility, Openness`**  
> **Статус:** Самостоятельно депонируемый научный препринт (`CC-BY-4.0` / `Apache-2.0`), **не** прошедший внешнее рецензирование. Все пер-семейные векторы `d_i` для независимой пересборки `2^G` тестов приложены в Appendix B.

## 1. Паспорт артефактов (`SHA-256`)
- `omri_paper13_kv_competent_empirical.json`: `01b9567c1944230ea6ff07abaa4b195020b9ad43811740a5798e0c5c0925808f`
- `omri_paper13_sensitivity_and_stats.json`: `1cf31f84384b64d284819f184bc75cac173de11952bae05979a5639648c28d09`
- `omri_paper13_prespec.json`: `5c8446c67b383adac10c067e9127df9b4e9ca387c1b7573f88844bcab8080820`
- `omri_paper13_tokenizer_swa_audit.json`: `ee99b1908762bc50f08d908c36cdd29c23a2d35c48c770a5e66136fc91a1168c`
- `OMRI v1.1.8` Source Bundle: `29a032c9386727341759cae43c285436109b8b4a65f9c2badded112cf43c60f9`

## 2. Итоговые проверки R3 (все R1+R2 P0/P1/P2 закрыты)
- `19` моделей (`16 BF16` + `1 FP32 SWA` + `2 FP16 G_0kv`), `G = 15`, `31,505` fwd calls, `max chain_err = 8.882e-15`, `G_0kv noop = 0.0`, `max VRAM = 11.835 GiB`.
- `gemma-3-1b-pt`†: **FP32 metadata**, номинал `26×643,072 = 16,719,872 B` vs физический SWA `22×301,056 + 4×643,072 = 9,195,520 B` (**`1.82×` запас VRAM в пользу eviction**, но `SnapKV KL = 4.7881`!).
- `pythia-2.8b`‡: `D = 80`, **per-head `g_v = 80`**, `kivi_bytes = 4,851,712` (`4.9354` eff. b/elem), `keep = 473`, `slack = 8,192 B/layer (0.17%)`.
- `SnapKV`: `avg_pool1d(kernel_size=5)`.
- `k_only4 - v_only4`: положителен при `T=1536 LATE` (`10/10`, `13/13`), **но не значим при `T=512 LATE`** (`254/1024, p=0.2480`; `434/8192, p=0.0530`).
- `TOST G_kv+hyb 1536 LATE`: `EQ‡ (non-robust, p=0.0493)`. `EARLY`: `EQ (floor*)`, `H2O` **не** запускался.
- `log(KL_Q10/KL_Q00)` на `G_kv=10`: `mean=+1.684, med=+1.259, k_2s=2/1024`.
- `Falcon3`: `+3.14e-7` проигрыш (`SnapKV` `7` побед / `2` поражения ex-`gemma3`†).

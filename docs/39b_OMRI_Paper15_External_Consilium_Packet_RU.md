# Внешний пакет аудита — OMRI Preprint #15 (`OMRI-EVICT-RETENTION-LOG`, `v1.2.0`)

- **Дата:** `2026-12-23 UTC`
- **Когорта:** `17` моделей (`13` primary `G_kv`, `2` hybrid, `2` `0-KV` engineering controls), единый `transformers` (`5.20.2`), `45,697` `forward`-вызовов на `2×15 GB Tesla T4 (bfloat16 non-TC)`.
- **Статус `Holm(2)`:** `DOWNGRADED_DESCRIPTIVE_LT8_LINEAGES` (`G_kv_comp = 7`, `0` primary confirmatory rejections):
  - `H1` (`H2O-75% vs H2O-50%` policy-reallocation `DiD`): mean `+79.687500 pp`, `p_raw = 0.015625`, `p_Holm(2) = 0.031250`, `p_Bonf(2) = 0.031250`, `reject = False` (`G < 8`);
  - `H2` (OLS slope `ln(Q10/Q00)` vs `log2(T/512)`): mean `+0.231581`, `p_raw = 0.140625`, `p_Holm(2) = 0.140625`, `reject = False`.
- **Conservation cells:** `450` (`15 × 6 × 5`, `0` violations).
- **SHA-256 (64 hex):** prespec `e673075f7a5c6f3212ae3456566f0a2861fc2e21db806a13c3a2aabd298cfde9`, empirical `92041bcebe696fd4eeb795a51b848d83a572917a4b073cdfc5b6ab1113568b41`, sensitivity `e972065f873cf63a2931a6c99648320033889c662f22c6e156d6ffc78ce45c35`.
- **Публикационный статус:** self-deposited scientific preprint, **не** рецензированная статья.

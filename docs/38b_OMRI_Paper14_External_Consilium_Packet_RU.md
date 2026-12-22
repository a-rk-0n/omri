# Внешний пакет аудита (R2) — OMRI Preprint #14 (`OMRI-KVCACHE-CONFIRM-7B`, `v1.1.9`)

- **Дата:** `2026-12-22 UTC`
- **Когорта:** `19` моделей (`2.6B–9.2B`) / `G=17` линий (`G_kv_comp = 8/12`, `G_hyb_comp = 1/3`, `G_0kv = 2`), `87,347` `forward`-вызовов на `2×15 GB Tesla T4 (bfloat16 non-TC)`.
- **Primary `Holm(3)`:** `3/3 REJECT` (`p_Holm(3) = 0.023438`); `H1 = 2.256×` (`4/256`, `Falcon3 = 0.68×`), `H2 = 1,126.6×` (`2/256`), `H3 = 183.5×` (`2/256`); на `1536 LATE` (`keep=502 > 128`) эвикция почти без потерь.
- **Hybrid `TOST`:** `INCONCLUSIVE_OR_NON_EQUIVALENT` (`Acc_pp`: EQUIVALENT `p=0.011719`; `S_nats`: INCONCLUSIVE `p=0.085938`).
- **SHA-256:** prespec `9a4de8a692f32b5901c61a0f9bc13837ee764c1dd66292afabc2f2fe87fa3c27`, empirical `15c142c2ac66d382cc29307d3a499dc60197dfc5e8a8c09ef5e8e15231f82d16`, sensitivity `404e30827e49ea33434b01e50f5c3f09f1cc01666c3f84c58022d47fcde09a2a`.
- **Статус:** self-deposited scientific preprint, **не** рецензированная статья.

# Пакет внешнего аудита — OMRI Preprint #16 (`OMRI-KVCACHE-PACKED-INT4`, `v1.2.1`)

> **Статус:** Самодепонированный научный препринт (НЕ рецензировался в академическом журнале/конференции). Локальная пре-спецификация `OMRI_PAPER16_KVCACHE_PACKED_INT4_V121`.

- **Empirical SHA-256:** `1882caf40d7165a54c4315a3d8dbbd8c5c3c89f53551df0738bbe6d0a7094725`
- **Sensitivity SHA-256:** `301f882490e42f72096b6cf3d88ff746d29d8dbcfe745c7bb55362d06d53aa1d`
- **Prespec SHA-256:** `159406b00b47d1bb02b63167cec3aae469415cf2f09516345c8b99ce86664dc5`
- **Extended Parity T4 SHA-256:** `0a42388fe7a5176ebb7bafe6907436ba1b793c922699c0c399f0e6e33c953fb4`
- **Когорта:** `17` моделей (`G_elig=13/13` primary + `3` SWA + `1` zero-KV), `transformers 5.20.2`, `triton 3.6.0/3.8.0`, `storage=65/65`, `finite_parity=15/15`.
- **Holm(3) (`CONFIRMATORY_GE8`):**
  - `H1`: mean=`-0.593436` (gmr `0.552×`), med=`-0.457155` (medr `0.633×`), `p_Holm(3)=0.000732`, `reject=True`
  - `H2`: mean=`-0.037217`, med=`-0.000070`, `p_Holm(3)=0.612549`, `reject=False` (equivalence not tested; drop-phi4 mean=`+0.003352`)
  - `H3`: mean=`0.624171` (gmr slowdown `1.867×`), med=`0.188655` (medr `1.208×`), `p_Holm(3)=0.000732`, `reject=True`

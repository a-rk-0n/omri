# Пакет внешнего аудита — OMRI Preprint #17 (`OMRI-ISOLATED-RECENT-SWEEP`, `v1.2.2`)

> **Статус:** Самодепонированный научный препринт CERN Zenodo (НЕ рецензировался в академическом журнале/конференции). Локальная пре-спецификация `OMRI_PAPER17_ISOLATED_RECENT_SWEEP_V122`.

- **Empirical SHA-256:** `f00443dc7a8af0ce2c4bb2393f5dc2ce249c3ea8baa7ccd2178bad96434aa0a3`
- **Sensitivity SHA-256:** `8fad25670262073fea3660a7f4a8fd529e5b415c79fb4e1916c06e4dd314de80`
- **Prespec SHA-256:** `13f2c18ddc5c6fd1bf09e0135cb6bb72aeca1d4d1b450df620495ff20598e64e`
- **Когорта:** `17` OK моделей (`G=8/13` gate-pass primary), `transformers 5.20.2`, `torch 2.11.0+cu130/2.14.1+cu130`, `triton 3.6.0/3.8.0`, `SDPA profiler=16/16`.
- **Holm(3) (`CONFIRMATORY_GE8`):**
  - `H1`: mean=`11.526187`, med=`12.444889`, `p_Holm(3)=0.023438`, `reject=True`
  - `H2`: mean=`1.192882`, med=`1.222230`, `p_Holm(3)=0.023438`, `reject=True`
  - `H3`: mean=`-0.069821`, med=`-0.052035`, `p_Holm(3)=0.195312`, `reject=False`

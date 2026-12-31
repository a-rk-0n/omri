# Contributing to `OMRI` (`Open LLM MRI`)

Thank you for helping audit, reproduce, and improve **`OMRI` (`Open LLM MRI`)**!

> **Core Motto:** `Science ≈ Result(Criticism) | Honesty, Reproducibility, Openness` — negative results, falsification attempts, and minimal reproducible bug reports are first-class scientific contributions.

## Local Setup

```bash
git clone https://github.com/a-rk-on/omri.git
cd omri
python -m pip install --upgrade pip
python -m pip install -e ".[scan]"   # or `-e .` for the NumPy-only core
```

## Running Verification Checks

1. **Python deterministic unit & property suite (`36/36`):**
   ```bash
   python -B -m unittest -v tests/test_omri_suite.py
   ```
   *(Historical alias `tests/test_omri_v1_0_6.py` remains intact for backward compatibility.)*
   The suite runs in pure `NumPy` environments and automatically enables `PyTorch`-backed checks when `torch` is installed.

2. **AST / Python `3.10` compatibility & CLI smoke check:**
   - Do **not** place backslashes inside `{...}` expressions in f-strings (PEP-701 compatibility for Python `3.10`/`3.11`).
   - Do **not** mutate `sys.path` or `sys.dont_write_bytecode` inside `omri/`.
   - Confirm CLI entry points work outside the repo root (`cwd="/"`):
     ```bash
     omri --version
     ```

3. **Companion Rust CLI:**
   ```bash
   cargo check --all-targets
   cargo test
   ```

## Scientific & Engineering Standards

- **Strict sequential versioning:** Patch and minor releases increment strictly sequentially (`1.1.6 -> 1.1.7 -> 1.1.8 -> 1.1.9 -> 1.2.0 -> ... -> 1.2.9 -> 1.3.0 -> 1.3.1 -> 1.3.2 -> 1.3.3`) while preserving 100% backward compatibility.
- **Zero silent fallbacks:** Report unsupported caches, dtype mismatches, and restore drifts explicitly (`OMRIError`, `CacheInspectionUnsupported`, `SnapshotRestoreError`, `IncompatibleReportsError`).
- **Exact conservation laws:** Any new subspace `KL` instrument must prove `FP64` log-sum-exp conservation (`|KL_full - KL_reconstructed| <= 1e-9` nats) and exact `Delta_T == 0` token-count invariance on counterfactual patches.
- **Zero external LLM-as-a-Judge:** Measurements remain deterministic and reproducible without calling third-party closed APIs.
- **Honest publication disclosure:** Archive outputs are self-deposited scientific preprints unless explicitly peer-reviewed by an academic journal or conference.

## License

By contributing, you agree that your contributions will be licensed under the **Apache License 2.0** (`LICENSE`).

# Security Policy

## Supported Versions

| Version | Supported |
| :--- | :---: |
| `1.1.x` (latest: `1.1.4`) | Yes |
| `<= 1.0.6` | Upgrade to latest `1.1.x` |

## Reporting a Vulnerability

If you discover a security issue in `OMRI` (`Open LLM MRI`) — including unsafe deserialization, path traversal, code execution via model loaders, CI policy bypasses in `omri --mode check`, or unexpected network activity in `--out-html` offline atlases — please report it responsibly via **GitHub Security Advisories** (private vulnerability reporting) on:

- https://github.com/a-rk-on/omri/security/advisories/new

Please include:
1. `OMRI` version (`omri --version`), Python/Rust version, and OS.
2. Minimal reproduction steps or JSON/JSONL fixture.
3. Expected vs. observed behavior.

We aim to acknowledge reports within **72 hours** and publish fixes with regression tests in the next sequential patch release.

## Security Design Guarantees

- **Opt-in custom model code:** `--trust-remote-code` is `False` by default.
- **Zero-CDN offline HTML Atlases:** `render_html_atlas` emits zero external network requests, zero third-party JS/CSS CDNs, and escapes all report strings with `html.escape`.
- **Strict RFC-8259 JSON serialization:** `atomic_write_json` enforces `allow_nan=False` and atomic temp-file replacement.
- **Deterministic CI gate:** `omri --mode check` operates strictly on local JSON files and returns explicit exit codes (`0` = `PASS_DEPLOY`, `2` = `BLOCK_POLICY_VIOLATION`).
- **Supply-chain provenance:** PyPI packages (`omri`, `open-llm-mri`) are built and published strictly via **GitHub Actions OIDC Trusted Publishing** (`pypa/gh-action-pypi-publish`) from `a-rk-on/omri`.

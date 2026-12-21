# Security Baseline

- **No patient data in Phase 00.** Future phases: treat all inputs as PHI — encrypt in transit/at rest,
  never log raw signals or identifiers (logging contract: metadata only), access control on any API.
- **Model supply chain**: fail-closed loading (VERIFIED + sha256). Unsigned/unverified weights never execute.
- **Dependencies**: pinned ranges in `pyproject.toml`; run `pip-audit` in CI as it matures. Minimal dep set.
- **Secrets**: `.env` only (git-ignored); commit `.env.example` with placeholders only.
- **Reporting**: open a private issue / contact maintainers; do not disclose publicly before a fix.

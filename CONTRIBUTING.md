# Contributing & Versioning Policy

1. **GitHub is canonical** for all code, specifications, tests, and manifests. Hugging Face mirrors versioned release artifacts linked to exact GitHub commit SHAs and tags.
2. **Staged Gates (G0–G4):** Every milestone requires passing tests, an updated `CHANGELOG.md`, a version tag (`vX.Y.Z`), a GitHub release, SHA-256 checksums in `manifests/`, and a synchronized Hugging Face snapshot. Prior tags and releases are never overwritten or deleted.
3. **Numerical Gate:** No network experiments may proceed unless the 19-test numerical stress suite passes.
4. **Hygiene:** Run `python scripts/check_hygiene.py` before committing. Never commit raw human data, credentials, or local absolute paths.

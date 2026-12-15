# Simulated data (test fixtures)

Synthetic tables for running `Analysis.ipynb` without `data/real/`. Results are for **pipeline verification only** — not for comparing to the published paper.

Regenerate (maintainers, requires local `data/real/`):

```bash
just build-simulated
# or: nix develop -c just build-simulated
```

See the private repo's `docs/SYNTHETIC_DATA_PLAN.md` for the threat model and build details.

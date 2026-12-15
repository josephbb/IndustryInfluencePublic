# Quantifying Industry Influence — reproducible analysis

Code and a **synthetic test dataset** for the analysis pipeline behind the paper.
Everything here runs on simulated data bundled in `data/simulated/`, so you can
reproduce the full pipeline — notebook → artifacts → compiled PDFs — without any
access to the underlying proprietary records.

> **Synthetic data notice.** `data/simulated/` contains fabricated records used only
> to exercise the pipeline. Numbers, figures, and tables produced here are **not**
> expected to match the published results. Compiled PDFs carry a red banner saying so.

## Quick start

The only prerequisite is [Nix](https://nixos.org/download) with flakes enabled.

```bash
# Full pipeline: notebook → artifacts → PDFs (~5–10 min the first time)
nix run .#all
```

Outputs: `paper/ArXiV.pdf`, `paper/Supplement.pdf`, plus regenerated `artifacts/`
and `paper/artifacts/`.

## Common commands

```bash
nix run .#all      # full pipeline (notebook + LaTeX)
nix run .#run      # execute the analysis notebook only
nix run .#latex    # compile the PDFs only
```

Prefer a shell? Enter the dev environment and use `just`:

```bash
nix develop
just               # list recipes
just everything    # full pipeline
just run           # notebook only
just latex-it      # compile PDFs
just kernel        # register a Jupyter kernel for interactive use
```

## Repository layout

```
Analysis.ipynb          # the analysis pipeline
src/                    # models, figures, utilities, LaTeX helpers
data/simulated/         # synthetic test bundle (CSVs + aggregate JSON)
paper/                  # manuscript sources + generated artifacts
scripts/                # environment + build helpers
flake.nix, justfile     # reproducible environment + task runner
pyproject.toml, uv.lock # pinned Python dependencies
```

## How it works

1. `Analysis.ipynb` reads `data/simulated/`, fits the models, and writes results to
   `artifacts/` (figures, tables, `results.json`).
2. `scripts/generate_macros.py` turns `results.json` into LaTeX macros; artifacts are
   copied into `paper/artifacts/`.
3. LaTeX compiles `paper/ArXiV.tex` and `paper/Supplement.tex` into PDFs.

`nix run .#all` performs all three steps end to end.

## Troubleshooting

- **First run is slow** — Nix builds the TeX Live + Python environment once, then caches it.
- **NumPy / shared-library errors** — always run inside `nix develop` (or via `nix run`),
  which provides the required system libraries.

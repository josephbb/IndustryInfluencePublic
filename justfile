# Default: show available recipes
default:
    @just --list

# Install Python deps from lockfile (called automatically by nix shellHook)
install:
    ./scripts/install-deps.sh

# Execute the analysis notebook on the synthetic test bundle
run:
    ./scripts/run-notebook.sh 0

# Regenerate LaTeX macros from artifacts/results.json
macros:
    ./scripts/install-deps.sh
    .venv/bin/python scripts/generate_macros.py

# Copy artifacts/tables and artifacts/figures → paper/artifacts/
sync-paper:
    ./scripts/sync-paper-artifacts.sh

# Macros + tables/figures for LaTeX
publish-artifacts: macros sync-paper

# Compile manuscript
latex-it:
    cd paper && pdflatex -interaction=nonstopmode ArXiV.tex
    cd paper && biber ArXiV
    cd paper && pdflatex -interaction=nonstopmode ArXiV.tex
    cd paper && pdflatex -interaction=nonstopmode ArXiV.tex
    cd paper && pdflatex -interaction=nonstopmode Supplement.tex
    cd paper && biber Supplement
    cd paper && pdflatex -interaction=nonstopmode Supplement.tex
    cd paper && pdflatex -interaction=nonstopmode Supplement.tex

# Full pipeline: notebook → artifacts → PDFs
everything: install run publish-artifacts latex-it
    @echo "Pipeline complete"

# Remove LaTeX aux files from paper/ (only if PDFs built; FORCE=1 to override)
clean-latex:
    ./scripts/clean-latex.sh

# Remove local Python env (.venv); keeps all generated outputs
clean-env:
    ./scripts/clean-env.sh

# Register a Jupyter kernel for interactive use (Jupyter/Cursor)
kernel:
    ./scripts/setup-kernel.sh

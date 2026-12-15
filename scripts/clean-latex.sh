#!/usr/bin/env bash
# Remove LaTeX auxiliary files from paper/ — but only if the PDFs built OK.
#
# If either PDF is missing, a compile failed: we KEEP everything (especially the
# .log files) so the error is debuggable. Never touches .tex/.bbl/.pdf/.sty/.bib.
#
# Env:
#   FORCE=1   clean aux files even if PDFs are missing (for a hard reset)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PAPER="$ROOT/paper"
cd "$PAPER"

PDFS=(ArXiV.pdf Supplement.pdf)
missing=0
for pdf in "${PDFS[@]}"; do
  if [[ ! -f "$pdf" ]]; then
    echo "Missing $pdf — compile likely failed." >&2
    missing=1
  fi
done

if [[ "$missing" -eq 1 && "${FORCE:-0}" != "1" ]]; then
  echo "Keeping LaTeX aux files for debugging (see paper/*.log)." >&2
  echo "Re-run after a successful build, or force with: FORCE=1 just clean-latex" >&2
  exit 1
fi

# Aux extensions (mirror .gitignore); keep .tex .bbl .pdf .sty .bib .bst latexmkrc.
exts=(aux bcf blg fdb_latexmk fls log out run.xml)

removed=0
for ext in "${exts[@]}"; do
  shopt -s nullglob
  for f in *."$ext"; do
    rm -f "$f"
    removed=$((removed + 1))
  done
  shopt -u nullglob
done

# Stray error/scratch files.
shopt -s nullglob
for f in *-SAVE-ERROR q.log; do
  rm -f "$f"
  removed=$((removed + 1))
done
shopt -u nullglob

if [[ "$removed" -eq 0 ]]; then
  echo "No LaTeX aux files to remove."
else
  echo "Removed ${removed} LaTeX aux file(s) from paper/ (kept .tex/.bbl/.pdf)."
fi

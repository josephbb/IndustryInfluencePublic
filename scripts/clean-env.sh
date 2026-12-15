#!/usr/bin/env bash
# Remove the local Python environment created by uv/nix develop.
# Keeps all generated outputs: artifacts/, paper/, data/, notebook, etc.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

removed=0

if [[ -d .venv ]]; then
  rm -rf .venv
  echo "Removed .venv"
  removed=1
fi

if [[ -d .jupyter ]]; then
  rm -rf .jupyter
  echo "Removed .jupyter"
  removed=1
fi

if [[ $removed -eq 0 ]]; then
  echo "No environment to remove (.venv / .jupyter not found)."
else
  echo "Outputs unchanged (artifacts/, paper/, data/, Analysis.ipynb, etc.)."
  echo "Re-enter with: nix develop   (or: just install)"
fi

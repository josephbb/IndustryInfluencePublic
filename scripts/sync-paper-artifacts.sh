#!/usr/bin/env bash
# Copy generated tables and figures from artifacts/ to paper/artifacts/.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if [[ ! -d artifacts ]]; then
  echo "No artifacts/ directory found." >&2
  exit 1
fi

mkdir -p paper/artifacts
total=0

for subdir in tables figures; do
  src="artifacts/${subdir}"
  dest="paper/artifacts/${subdir}"
  count=0

  if [[ -d "$src" ]]; then
    mkdir -p "$dest"
    shopt -s nullglob
    for f in "$src"/*; do
      [[ -f "$f" ]] || continue
      cp -f "$f" "$dest/"
      count=$((count + 1))
    done
    shopt -u nullglob
  fi

  echo "Synced ${count} file(s) to paper/artifacts/${subdir}/"
  total=$((total + count))
done

if [[ $total -eq 0 ]]; then
  echo "Nothing to sync (artifacts/tables and artifacts/figures are empty or missing)." >&2
  exit 1
fi

echo "Done — ${total} file(s) copied to paper/artifacts/"

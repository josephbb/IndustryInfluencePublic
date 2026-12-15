#!/usr/bin/env bash
# Set up a Jupyter kernel for Cursor/interactive use.
# Uses uv's managed Python (not Nix store) so the kernel works outside `nix develop`.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if ! command -v uv >/dev/null 2>&1; then
  echo "uv not found. Run: nix develop" >&2
  exit 1
fi

# Don't use Nix Python for this venv — Cursor won't have Nix LD_LIBRARY_PATH.
unset UV_PYTHON

uv venv .venv --allow-existing
uv export --frozen --no-emit-workspace --no-hashes -o /tmp/iasimple-reqs.txt
uv pip install -r /tmp/iasimple-reqs.txt --python .venv/bin/python
uv pip install pip --python .venv/bin/python

.venv/bin/python -c "import ipykernel, pip, pymc, zmq; print('env ok')"

jupyter kernelspec uninstall iasimple -y 2>/dev/null || true
.venv/bin/python -m ipykernel install --user --name iasimple --display-name "Python (iasimple)"

echo ""
echo "Kernel registered. In Cursor select:"
echo "  Python (iasimple)"
echo "  or interpreter: $ROOT/.venv/bin/python"
cat ~/.local/share/jupyter/kernels/iasimple/kernel.json

#!/usr/bin/env bash
# Execute Analysis.ipynb using the project .venv and a project-local kernelspec.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# Mode: auto (default) | 1/real | 0/synthetic.
#   auto  → honor a pre-set IASIMPLE_USE_REAL, else use real iff
#           data/real/Literature.csv exists (maintainer has it; public clones don't)
#   1     → force real
#   0     → force synthetic
mode="${1:-auto}"
case "$mode" in
  1|real)       export IASIMPLE_USE_REAL=1 ;;
  0|synthetic)  export IASIMPLE_USE_REAL=0 ;;
  auto|"")
    if [[ -z "${IASIMPLE_USE_REAL:-}" ]]; then
      if [[ -f data/real/Literature.csv ]]; then
        export IASIMPLE_USE_REAL=1
      else
        export IASIMPLE_USE_REAL=0
      fi
    fi
    ;;
  *)
    echo "run-notebook.sh: unknown mode '$mode' (use auto|1|real|0|synthetic)" >&2
    exit 2
    ;;
esac

if [[ "${IASIMPLE_USE_REAL}" != "1" ]]; then
  echo "Analysis mode: SYNTHETIC (data/simulated/)"
  # Synthetic mode never uses the GPU (BERTopic/sentence-transformers only run
  # when use_real=1). Hide CUDA so importing torch can't block on a contended
  # desktop GPU, and so the public pipeline stays CPU-only / portable.
  export CUDA_VISIBLE_DEVICES=""
  # Sample chains sequentially in the unattended pipeline: avoids PyMC
  # multiprocessing worker deadlocks. Result-identical (same chains/seed).
  export IASIMPLE_SAMPLE_CORES="${IASIMPLE_SAMPLE_CORES:-1}"
else
  echo "Analysis mode: REAL (data/real/)"
fi

# The Nix macOS compiler can link PyTensor extensions without debug symbols.
if [[ "$(uname -s)" == Darwin ]]; then
  export PYTENSOR_FLAGS="gcc__cxxflags=-g0${PYTENSOR_FLAGS:+,$PYTENSOR_FLAGS}"
fi

"${ROOT}/scripts/install-deps.sh"

export PATH="${ROOT}/.venv/bin:${PATH}"
export JUPYTER_PATH="${ROOT}/.jupyter/share/jupyter"

"${ROOT}/.venv/bin/python" -m ipykernel install --prefix=.jupyter --name=iasimple

"${ROOT}/.venv/bin/jupyter-nbconvert" \
  --to notebook \
  --execute Analysis.ipynb \
  --inplace \
  --ExecutePreprocessor.kernel_name=iasimple

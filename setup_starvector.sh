#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

if ! command -v conda >/dev/null 2>&1 && [[ -x "$HOME/miniforge3/bin/conda" ]]; then
  export PATH="$HOME/miniforge3/bin:$PATH"
fi
if ! command -v conda >/dev/null 2>&1; then
  echo "Conda was not found inside this Ubuntu/WSL distro. Install Linux Miniforge here; Windows Anaconda is separate." >&2
  exit 1
fi
conda_base="$(conda info --base)"
# Conda activation hooks may read environment variables that are unset.
set +u
source "$conda_base/etc/profile.d/conda.sh"
if ! conda run -n starvector python -c 'import sys' >/dev/null 2>&1; then
  conda env create -f environment-starvector.yml
fi
conda activate starvector
set -u
export MAX_JOBS="${MAX_JOBS:-2}"
python -m pip install psutil packaging ninja wheel setuptools
# Keep wheel build and cache on the same filesystem under WSL.
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$HOME/.cache/pip}"
export TMPDIR="$PIP_CACHE_DIR/starvector-tmp"
mkdir -p "$TMPDIR"
if ! python -c 'import flash_attn; assert flash_attn.__version__ == "2.7.3"' 2>/dev/null; then
  if python -c 'import torch,sys,platform; sys.exit(not (sys.version_info[:2] == (3,11) and platform.machine() == "x86_64" and torch.__version__.startswith("2.5.") and (torch.version.cuda or "").startswith("12.") and not torch._C._GLIBCXX_USE_CXX11_ABI))'; then
    wheel="flash_attn-2.7.3+cu12torch2.5cxx11abiFALSE-cp311-cp311-linux_x86_64.whl"
    if [[ -f "$ROOT/$wheel" ]]; then
      echo "Installing local FlashAttention wheel"
      printf '%s  %s\n' 'b1243e9b86687348a5ab03a073abacdf8e3d5e9e4b7e5326a183f47348c5dfba' "$wheel" | sha256sum -c -
      python -m pip install --no-deps "$ROOT/$wheel"
    else
      python -m pip install --no-deps "https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.3/${wheel/+/%2B}"
    fi
  else
    python -m pip install --no-build-isolation flash_attn==2.7.3
  fi
fi
python -m pip install --only-binary=flash-attn --no-build-isolation -e ./upstream/star-vector
python -m pip install cairosvg scikit-image resvg-py==0.6.0

export HF_HOME="${HF_HOME:-$ROOT/models/huggingface}"
python -c "import torch, transformers; print('torch', torch.__version__, 'cuda', torch.cuda.is_available()); print('transformers', transformers.__version__)"
if [[ "${1:-}" == "--run" ]]; then
  python -c 'import flash_attn, torch; print(torch.cuda.get_device_name(0))'
  if [[ ! -f benchmark/manifest.csv ]]; then
    python build_dataset.py
  fi
  if [[ ! -f benchmark/methods_manifest.csv ]]; then
    python build_preprocessing.py
  fi
  for method in baseline median quantize; do
    python -u infer.py starvector --method "$method" --resume
    python evaluate.py "predictions/starvector/$method" --renderer resvg
  done
else
  echo "Run experiments with: bash setup_starvector.sh --run"
fi

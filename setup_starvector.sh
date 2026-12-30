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
if ! command -v nvcc >/dev/null 2>&1; then
  echo "nvcc is missing from the starvector environment; cuda-nvcc should be installed from environment-starvector.yml." >&2
  exit 1
fi
export MAX_JOBS="${MAX_JOBS:-2}"
python -m pip install psutil packaging ninja wheel setuptools
python -m pip install --no-build-isolation -e ./upstream/star-vector
python -m pip install cairosvg scikit-image

export HF_HOME="${HF_HOME:-$ROOT/models/huggingface}"
python -c "import torch, transformers; print('torch', torch.__version__, 'cuda', torch.cuda.is_available()); print('transformers', transformers.__version__)"
echo "Run inference with: python infer.py starvector --method baseline"

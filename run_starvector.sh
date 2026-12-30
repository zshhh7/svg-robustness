#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
if [[ -f "$HOME/miniforge3/etc/profile.d/conda.sh" ]]; then
  source "$HOME/miniforge3/etc/profile.d/conda.sh"
else
  source "$(conda info --base)/etc/profile.d/conda.sh"
fi
conda activate starvector
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
python -c 'import torch; print(torch.cuda.get_device_name(0))'
for file in config.json model-00001-of-00002.safetensors model-00002-of-00002.safetensors; do
  if [[ ! -s "models/starvector-1b-im2svg/$file" ]]; then
    echo "Missing local model file: $file" >&2
    exit 1
  fi
done
for method in baseline median quantize; do
  python -u infer.py starvector --method "$method" --resume
  python evaluate.py "predictions/starvector/$method" --renderer resvg
done

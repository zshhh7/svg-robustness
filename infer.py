"""Run in the selected model's official environment."""
import argparse
import csv
import os
import runpy
import sys
from pathlib import Path

from PIL import Image
from transformers import set_seed

root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("model", choices=["starvector", "omnisvg"])
parser.add_argument("--method", choices=["baseline", "median", "quantize"], default="baseline")
args = parser.parse_args()
inputs = root / "benchmark/inputs" if args.method == "baseline" else root / "benchmark/methods" / args.method
outputs = root / "predictions" / args.model / args.method
outputs.mkdir(parents=True, exist_ok=True)
set_seed(2026)

if args.model == "omnisvg":
    repo = root / "upstream/OmniSVG"
    os.chdir(repo)
    sys.path.insert(0, str(repo))
    sys.argv = ["inference.py", "--task", "image-to-svg", "--model-size", "4B",
                "--input", str(inputs), "--output", str(outputs), "--num-candidates", "1"]
    runpy.run_path(str(repo / "inference.py"), run_name="__main__")
else:
    import torch
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        "starvector/starvector-1b-im2svg", torch_dtype=torch.float16, trust_remote_code=True
    ).cuda().eval()
    with (root / "benchmark/manifest.csv").open() as manifest, torch.inference_mode():
        for row in csv.DictReader(manifest):
            path = inputs / row["input"]
            with Image.open(path) as image:
                pixels = model.model.processor(image, return_tensors="pt")["pixel_values"].cuda()
            raw = model.generate_im2svg({"image": pixels}, max_length=4000)[0]
            (outputs / path.with_suffix(".svg").name).write_text(raw, encoding="utf-8")

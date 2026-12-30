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
parser.add_argument("--resume", action="store_true", help="Skip completed StarVector predictions")
parser.add_argument("--limit", type=int, help="Process the first N manifest entries with StarVector")
args = parser.parse_args()
inputs = root / "benchmark/inputs" if args.method == "baseline" else root / "benchmark/methods" / args.method
outputs = root / "predictions" / args.model / args.method
set_seed(2026)

if args.model == "omnisvg":
    outputs.mkdir(parents=True, exist_ok=True)
    repo = root / "upstream/OmniSVG"
    os.chdir(repo)
    sys.path.insert(0, str(repo))
    sys.argv = ["inference.py", "--task", "image-to-svg", "--model-size", "4B",
                "--input", str(inputs), "--output", str(outputs), "--num-candidates", "1"]
    runpy.run_path(str(repo / "inference.py"), run_name="__main__")
else:
    import torch
    from transformers import AutoModelForCausalLM

    folder = root / "models/starvector-1b-im2svg"
    local = (folder / "config.json").exists()
    if local:
        from local_starvector import LocalStarVector
        device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cpu":
            outputs = root / "predictions/starvector-cpu" / args.method
        print(f"Loading local StarVector 1B on {device}", flush=True)
        model = LocalStarVector(folder, device)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            "starvector/starvector-1b-im2svg", torch_dtype=torch.float16, trust_remote_code=True
        ).cuda().eval()
    outputs.mkdir(parents=True, exist_ok=True)
    with (root / "benchmark/manifest.csv").open() as manifest, torch.inference_mode():
        rows = list(csv.DictReader(manifest))[:args.limit]
        for index, row in enumerate(rows, 1):
            path = inputs / row["input"]
            target = outputs / path.with_suffix(".svg").name
            if args.resume and target.exists() and target.stat().st_size:
                continue
            print(f"{args.method} [{index}/{len(rows)}] {path.name}", flush=True)
            set_seed(int(row["seed"]))
            with Image.open(path) as image:
                if local:
                    raw = model.predict(image)
                else:
                    pixels = model.model.processor([image], return_tensors="pt")["pixel_values"].cuda()
                    raw = model.generate_im2svg({"image": pixels}, max_length=4000)[0]
            temp = target.with_suffix(".svg.tmp")
            temp.write_text(raw, encoding="utf-8")
            temp.replace(target)

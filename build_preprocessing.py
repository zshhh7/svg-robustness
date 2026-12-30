"""Prepare paired inputs for lightweight anti-noise preprocessing comparisons."""
import csv
import hashlib
from pathlib import Path

from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "benchmark"
SOURCE = DATA / "inputs"
METHODS = {
    "median": lambda image: image.filter(ImageFilter.MedianFilter(size=3)),
    "quantize": lambda image: image.quantize(colors=16).convert("RGB"),
}


def main():
    rows = []
    manifest = list(csv.DictReader((DATA / "manifest.csv").open(encoding="utf-8")))
    for method, transform in METHODS.items():
        output = DATA / "methods" / method
        output.mkdir(parents=True, exist_ok=True)
        for record in manifest:
            name = record["input"]
            destination = output / name
            with Image.open(SOURCE / name) as image:
                transform(image.convert("RGB")).save(destination)
            rows.append([method, name, hashlib.sha256(destination.read_bytes()).hexdigest()])
    with (DATA / "methods_manifest.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["method", "input", "sha256"])
        writer.writerows(rows)
    print(f"Prepared {len(manifest)} inputs for each of {len(METHODS)} preprocessing methods")


if __name__ == "__main__":
    main()

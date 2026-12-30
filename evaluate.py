"""Score model outputs against clean raster references."""
import argparse
import csv
import io
import math
from collections import Counter
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image, ImageColor
from skimage.metrics import structural_similarity

root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("predictions", type=Path)
parser.add_argument("--renderer", choices=["cairo", "resvg"], default="cairo")
parser.add_argument("--limit", type=int, help="Evaluate only the first N manifest entries")
args = parser.parse_args()
if args.limit is not None and args.limit < 1:
    parser.error("--limit must be positive")
if args.renderer == "resvg":
    import resvg_py
else:
    import cairosvg
if not args.predictions.is_dir():
    parser.error("Prediction directory is missing")
with (root / "benchmark/manifest.csv").open() as f:
    rows = list(csv.DictReader(f))[:args.limit]


def path_point_count(data):
    tokens = re.findall(r"[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?|[A-Za-z]", data or "")
    args_per_group = {"M": 2, "L": 2, "T": 2, "H": 1, "V": 1, "C": 6, "S": 4, "Q": 4, "A": 7}
    points_per_group = {"M": 1, "L": 1, "T": 1, "H": 1, "V": 1, "C": 3, "S": 2, "Q": 2, "A": 1}
    total = 0
    command = None
    i = 0
    while i < len(tokens):
        if tokens[i].isalpha():
            command = tokens[i].upper()
            i += 1
            if command == "Z":
                command = None
                continue
        if command not in args_per_group:
            i += 1
            continue
        start = i
        while i < len(tokens) and not tokens[i].isalpha():
            i += 1
        groups = (i - start) // args_per_group[command]
        total += groups * points_per_group[command]
        if command == "M" and groups > 1:
            total += groups - 1
        if command == "M":
            command = "L"
    return total


def fill_colors(svg_root):
    colors = []
    for element in svg_root.iter():
        values = [element.get("fill", "")]
        values.extend(re.findall(r"(?:^|;)\s*fill\s*:\s*([^;]+)", element.get("style", ""), flags=re.I))
        values.extend(re.findall(r"stop-color\s*:\s*([^;]+)", element.get("style", ""), flags=re.I))
        if element.tag.split("}")[-1] == "stop":
            values.append(element.get("stop-color", ""))
        for value in values:
            value = value.strip()
            if not value or value.lower() == "none" or value.lower().startswith("url("):
                continue
            try:
                rgba = ImageColor.getcolor(value, "RGBA")
                if rgba[3] > 0:
                    colors.append(rgba[:3])
            except ValueError:
                continue
    return colors


def fill_color_error(svg_root, reference):
    colors = fill_colors(svg_root)
    if not colors:
        return ""
    palette = reference.quantize(colors=16).convert("RGB").getcolors(224 * 224)
    reference_colors = [color for _, color in palette]
    distances = [min(math.sqrt(sum((a - b) ** 2 for a, b in zip(color, ref))) / math.sqrt(3 * 255**2)
                     for ref in reference_colors) for color in colors]
    return float(np.mean(distances))
for row in rows:
    path = args.predictions / Path(row["input"]).with_suffix(".svg")
    row.update(valid=0, status="missing", mse="", psnr="", ssim="", paths="",
               path_points="", fill_color_error="", gradients="", bytes="")
    if not path.exists():
        continue
    try:
        raw = path.read_bytes()
        xml = ET.fromstring(raw)
        if xml.tag.split("}")[-1] != "svg":
            raise ValueError("Root element must be SVG")
        tags = Counter(e.tag.split("}")[-1] for e in xml.iter())
        if args.renderer == "resvg":
            raster = resvg_py.svg_to_bytes(svg_string=raw.decode("utf-8"), width=224,
                                           height=224, background="white")
        else:
            raster = cairosvg.svg2png(bytestring=raw, output_width=224, output_height=224, background_color="white")
        pred = np.asarray(Image.open(io.BytesIO(raster)).convert("RGB"), dtype=float) / 255
        with Image.open(root / "benchmark/inputs" / row["reference"]) as ref_image:
            ref_image = ref_image.convert("RGB")
            ref = np.asarray(ref_image, dtype=float) / 255
        mse = np.mean((pred - ref) ** 2)
        row.update(valid=1, status="ok", mse=mse, psnr=-10*math.log10(mse) if mse else math.inf,
                   ssim=structural_similarity(ref, pred, data_range=1, channel_axis=2), paths=tags["path"],
                   path_points=sum(path_point_count(e.get("d", "")) for e in xml.iter()
                                   if e.tag.split("}")[-1] == "path"),
                   fill_color_error=fill_color_error(xml, ref_image),
                   gradients=tags["linearGradient"] + tags["radialGradient"], bytes=len(raw))
    except Exception as error:
        row["status"] = f"{type(error).__name__}: {error}"
with (args.predictions / "scores.csv").open("w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
metric_names = ("mse", "psnr", "ssim", "paths", "path_points", "fill_color_error", "gradients", "bytes")
groups = {}
for row in rows:
    groups.setdefault((row["condition"], row["level"]), []).append(row)
with (args.predictions / "summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
    fields = ["condition", "level", "samples", "renderable", "valid_rate"] + [f"mean_{m}" for m in metric_names]
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    for (condition, level), group in sorted(groups.items()):
        valid = [r for r in group if r["valid"]]
        summary = {"condition": condition, "level": level, "samples": len(group),
                   "renderable": len(valid), "valid_rate": len(valid) / len(group)}
        for metric in metric_names:
            values = [float(r[metric]) for r in valid if r[metric] != ""]
            summary[f"mean_{metric}"] = float(np.mean(values)) if values else ""
        writer.writerow(summary)
print(f"Renderable SVG: {sum(r['valid'] for r in rows)}/{len(rows)}; summaries: {len(groups)}")

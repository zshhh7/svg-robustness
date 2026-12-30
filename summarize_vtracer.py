from pathlib import Path
import csv
from statistics import mean

root = Path(__file__).resolve().parent / "predictions/vtracer"
methods = ("baseline", "median", "quantize")
scores = {}
for method in methods:
    with (root / method / "scores.csv").open(encoding="utf-8-sig") as f:
        scores[method] = {r["input"]: r for r in csv.DictReader(f)}

base = scores["baseline"]
if any(group.keys() != base.keys() for group in scores.values()):
    raise ValueError("Input sets differ")
groups = ["all_degraded"] + sorted({r["condition"] for r in base.values()})
with (root / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["condition", "method", "pairs", "ssim", "delta_ssim", "improved",
                     "psnr", "mse", "paths", "bytes"])
    for condition in groups:
        names = [name for name, r in base.items()
                 if (r["condition"] != "clean" if condition == "all_degraded"
                     else r["condition"] == condition)
                 and all(s[name]["valid"] == "1" for s in scores.values())]
        for method, rows in scores.items():
            delta = [float(rows[n]["ssim"]) - float(base[n]["ssim"]) for n in names]
            metrics = [mean(float(rows[n][k]) for n in names)
                       for k in ("ssim", "psnr", "mse", "paths", "bytes")]
            writer.writerow([condition, method, len(names), metrics[0], mean(delta),
                             sum(x > 0 for x in delta), *metrics[1:]])

"""CPU reference experiment. Install vtracer==1.1.0 and resvg-py==0.6.0."""
import csv
from pathlib import Path
import subprocess
import sys

import vtracer

root = Path(__file__).resolve().parent
data = root / "benchmark"
with (data / "manifest.csv").open(encoding="utf-8") as f:
    names = [row["input"] for row in csv.DictReader(f)]

for method in ("baseline", "median", "quantize"):
    source = data / "inputs" if method == "baseline" else data / "methods" / method
    dest = root / "predictions" / "vtracer" / method
    dest.mkdir(parents=True, exist_ok=True)
    for name in names:
        path = dest / Path(name).with_suffix(".svg")
        vtracer.convert_file(str(source / name), str(path))
    print(method, len(names), flush=True)
    subprocess.run([sys.executable, str(root / "evaluate.py"), str(dest),
                    "--renderer", "resvg"], check=True)

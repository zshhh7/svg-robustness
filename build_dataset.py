"""Build paired image-to-SVG robustness inputs from the official demo images."""
import csv
import hashlib
import io
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps, ImageDraw

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "benchmark"
PARAMS = {"jpeg": (75, 40, 15), "webp": (65, 30, 8), "blur": (0.6, 1.2, 2.4),
          "resize": (160, 96, 48), "sharpen": (100, 200, 400),
          "brightness": (0.85, 0.65, 0.45), "saturation": (0.75, 0.4, 0.0),
          "color_shift": (6, 14, 26), "local_color": (6, 14, 26)}


def degrade(im, kind, value, seed):
    if kind in ("jpeg", "webp"):
        buf = io.BytesIO()
        im.save(buf, format=kind.upper(), quality=value)
        buf.seek(0)
        return Image.open(buf).convert("RGB")
    if kind == "blur":
        return im.filter(ImageFilter.GaussianBlur(value))
    if kind == "resize":
        return im.resize((value, value), Image.Resampling.LANCZOS).resize(im.size, Image.Resampling.BICUBIC)
    if kind == "sharpen":
        return im.filter(ImageFilter.UnsharpMask(2, value, 1))
    if kind == "brightness":
        return ImageEnhance.Brightness(im).enhance(value)
    if kind == "saturation":
        return ImageEnhance.Color(im).enhance(value)
    pixels = np.array(im, dtype=np.int16)
    if kind == "color_shift":
        pixels += [value, 0, -value]
    else:
        # Select one connected foreground region via flood fill, then modulate its interior.
        colors, counts = np.unique(pixels.reshape(-1, 3), axis=0, return_counts=True)
        color = colors[np.argmax(np.where(colors.min(axis=1) < 225, counts, 0))]
        mask = np.all(pixels == color, axis=2)
        rng = np.random.default_rng(seed)
        y, x = rng.permutation(np.argwhere(mask))[0]
        region = Image.fromarray(mask.astype("uint8")).copy()
        ImageDraw.floodfill(region, (int(x), int(y)), 2)
        yy, xx = np.indices(mask.shape)
        wave = np.rint(value * np.cos((xx-x)/11 + (yy-y)/19)).astype(np.int16)
        pixels += ((np.array(region) == 2) * wave)[:, :, None]
    return Image.fromarray(pixels.clip(0, 255).astype("uint8"))


def main():
    inputs = DATA / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    sources = sorted((ROOT / "upstream/star-vector/assets/examples").glob("*.png"))
    if not sources:
        raise FileNotFoundError("StarVector demo images are missing")
    rows = []
    for source in sources:
        rgba = Image.open(source).convert("RGBA")
        white = Image.new("RGB", rgba.size, "white")
        white.paste(rgba, mask=rgba.getchannel("A"))
        clean = ImageOps.pad(white, (224, 224), color="white")
        color_fraction = (np.ptp(np.asarray(clean), axis=2) > 8).mean()
        ref = f"{source.stem}_clean.png"
        seed = int(source.stem.split("-")[-1]) + 2026
        conditions = [("clean", 0, 0)] + [(k, i, v) for k, vs in PARAMS.items() for i, v in enumerate(vs, 1)]
        for kind, level, value in conditions:
            if kind == "saturation" and color_fraction < 0.01:
                continue
            image = clean if level == 0 else degrade(clean, kind, value, seed)
            if level and np.array_equal(np.asarray(image), np.asarray(clean)):
                raise ValueError(f"Unchanged degradation: {source.stem} {kind} {level}")
            name = ref if level == 0 else f"{source.stem}_{kind}_{level}.png"
            dest = inputs / name
            image.save(dest)
            rows.append([name, ref, source.stem, kind, level, value, seed, hashlib.sha256(dest.read_bytes()).hexdigest()])
    with (DATA / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["input", "reference", "source", "condition", "level", "parameter", "seed", "sha256"])
        writer.writerows(rows)
    print(f"{len(sources)} sources, {len(rows)} inputs")


if __name__ == "__main__":
    main()

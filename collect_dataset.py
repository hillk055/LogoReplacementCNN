"""Download a small seed set of logos and create reproducible crop augmentations.

The augmented holdout is a pipeline smoke-test, not an independent-source benchmark.
See DATASET.md before using metrics to estimate real-world performance.
"""
from __future__ import annotations

import csv
import io
import random
import shutil
import argparse
from datetime import date
from pathlib import Path

import requests
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

ROOT = Path("data")
KBR = {
    "kbr_blue_insa": "https://www.insaonline.org/images/default-source/default-album/kbr-logo_final-20197a4b853d-5032-4eb1-b431-8187a41cc382.png?sfvrsn=32fd89a9_1",
    "kbr_legacy_red": "https://logo.stocklight.com/NYSE/KBR_original.png",
}
COMMONS = {
    "halliburton": "Halliburton logo.svg",
    "bechtel": "Bechtel logo 2023.svg",
    "fluor": "Fluor1.svg",
    "worley": "Worley logo.svg",
    "aecom": "AECOM logo.svg",
}


def get_image(source: str) -> Image.Image:
    headers = {"User-Agent": "KBRLogoClassifierDataset/1.0 (research prototype)"}
    if source.startswith("commons:"):
        title = "File:" + source.split(":", 1)[1]
        api = "https://commons.wikimedia.org/w/api.php"
        response = requests.get(api, params={"action": "query", "format": "json", "titles": title,
                                             "prop": "imageinfo", "iiprop": "url", "iiurlwidth": 1000},
                                headers=headers, timeout=30)
        response.raise_for_status()
        pages = response.json()["query"]["pages"]
        page = next(iter(pages.values()))
        url = page["imageinfo"][0].get("thumburl") or page["imageinfo"][0]["url"]
        response = requests.get(url, headers=headers, timeout=30)
    else:
        response = requests.get(source, headers=headers, timeout=30)
    response.raise_for_status()
    img = Image.open(io.BytesIO(response.content)).convert("RGBA")
    img.thumbnail((1000, 700), Image.Resampling.LANCZOS)
    return img


def variant(logo: Image.Image, rng: random.Random, index: int) -> Image.Image:
    # Place the mark on clean or lightly noisy page-like backgrounds, then vary scale/position.
    w, h = rng.choice([(320, 180), (420, 220), (280, 180), (360, 260)])
    bg = Image.new("RGB", (w, h), rng.choice(["white", "#fafafa", "#f1f3f5", "#fffdf8"]))
    draw = ImageDraw.Draw(bg)
    if rng.random() < 0.55:
        for y in range(rng.randrange(15, h // 2), h, rng.randrange(24, 39)):
            draw.line((0, y, w, y), fill=rng.choice(["#eeeeee", "#e6e8ea", "#f0f0f0"]), width=1)
    if rng.random() < 0.3:
        x0 = rng.randrange(0, w // 3)
        draw.rectangle((x0, 0, min(w, x0 + rng.randrange(12, 35)), h), fill="#eaf0f5")
    max_w = int(w * rng.uniform(0.42, 0.86))
    max_h = int(h * rng.uniform(0.25, 0.60))
    fg = logo.copy()
    fg.thumbnail((max_w, max_h), Image.Resampling.LANCZOS)
    if rng.random() < 0.35:
        fg = ImageEnhance.Contrast(fg.convert("RGB")).enhance(rng.uniform(0.72, 1.15)).convert("RGBA")
    x = rng.randrange(0, max(1, w - fg.width + 1))
    y = rng.randrange(0, max(1, h - fg.height + 1))
    bg.paste(fg, (x, y), fg if fg.mode == "RGBA" else None)
    if rng.random() < 0.25:
        bg = bg.filter(ImageFilter.GaussianBlur(rng.uniform(0.15, 0.7)))
    return bg


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="replace the existing data/ folder")
    args = parser.parse_args()
    rng = random.Random(42)
    if ROOT.exists() and not args.force:
        raise SystemExit("data/ already exists; review/backup it, then rerun with --force to replace")
    if ROOT.exists():
        shutil.rmtree(ROOT)
    sources = {}
    for name, url in KBR.items():
        sources[name] = ("kbr", url, get_image(url))
    for name, filename in COMMONS.items():
        page = "https://commons.wikimedia.org/wiki/File:" + requests.utils.quote(filename.replace(" ", "_"))
        sources[name] = ("not_kbr", page, get_image("commons:" + filename))

    rows = []
    for source_id, (label, source_url, logo) in sources.items():
        for i in range(40):
            split = "train" if i < 28 else "val" if i < 34 else "test"
            out = ROOT / split / label / f"{source_id}_{i:03d}.jpg"
            out.parent.mkdir(parents=True, exist_ok=True)
            variant(logo, rng, i).save(out, quality=92)
            rows.append({"file": str(out), "label": label, "source_id": source_id,
                         "source_page": source_url, "retrieved": date.today().isoformat(),
                         "variant_index": i, "split": split,
                         "license_note": "KBR web asset; verify permissions" if label == "kbr" else
                                        "Wikimedia Commons source page; retain attribution/license metadata"})
    with (ROOT / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    print(f"Wrote {len(rows)} images and manifest to {ROOT}/")


if __name__ == "__main__":
    main()

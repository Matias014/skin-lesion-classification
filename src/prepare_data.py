import os
import shutil

import pandas as pd
from PIL import Image

SHORT_SIDE = 384


def resize_short_side(img, size):
    w, h = img.size
    if min(w, h) <= size:
        return img
    scale = size / min(w, h)
    return img.resize((round(w * scale), round(h * scale)), Image.Resampling.BILINEAR)


def prepare(splits_path, img_dir, out_dir):
    splits = pd.read_csv(splits_path)
    for row in splits.itertuples():
        dst_dir = os.path.join(out_dir, row.split, row.diagnostic)
        os.makedirs(dst_dir, exist_ok=True)
        img = Image.open(os.path.join(img_dir, row.img_id)).convert("RGB")
        img = resize_short_side(img, SHORT_SIDE)
        img.save(os.path.join(dst_dir, row.img_id))
    shutil.copy(splits_path, out_dir)


if __name__ == "__main__":
    out_dir = "data/prepared"
    if os.path.isdir(out_dir):
        shutil.rmtree(out_dir)
    prepare("results/splits.csv", "data/images", out_dir)
    archive = shutil.make_archive("data/pad_ufes_20_prepared", "zip", out_dir)
    print(f"Gotowe: {archive}, {os.path.getsize(archive) / 1e6:.0f} MB")

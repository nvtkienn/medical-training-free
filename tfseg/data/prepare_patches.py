"""Resample BCSS ROIs to a target MPP and cut fixed-size tiles.

Output (work_dir):
    tiles/images/<tile_id>.png   RGB
    tiles/masks/<tile_id>.png    raw BCSS codes (uint8), padding = ignore_label
    metadata.csv                 one row per tile (+ per-class area fractions over valid pixels)

Usage:
    python -m tfseg.data.prepare_patches --paths configs/paths.local.yaml --data configs/data.yaml
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from PIL import Image
from tqdm import tqdm

from tfseg.data.bcss import index_bcss, binary_target

Image.MAX_IMAGE_PIXELS = None


def resample_pair(img: Image.Image, mask: Image.Image, factor: float
                  ) -> tuple[Image.Image, Image.Image]:
    """factor = source_mpp / target_mpp (<1 means downsample). Image: area filter, mask: nearest."""
    if abs(factor - 1.0) < 1e-6:
        return img, mask
    w, h = img.size
    nw, nh = max(1, round(w * factor)), max(1, round(h * factor))
    return img.resize((nw, nh), Image.BOX), mask.resize((nw, nh), Image.NEAREST)


def tile_starts(length: int, tile: int, stride: int) -> list[int]:
    """Start offsets covering [0, length) on a regular grid. The last tile is PADDED (ignore label)
    rather than shifted back, so with stride == tile no pixel appears in two tiles (overlap
    would double-count test pixels in the cumulative Dice). Mostly-padding tiles are later
    dropped by min_valid_frac."""
    return list(range(0, max(length, 1), stride))


def cut_tiles(img: np.ndarray, mask: np.ndarray, tile: int, stride: int, ignore_label: int):
    H, W = mask.shape
    for y in tile_starts(H, tile, stride):
        for x in tile_starts(W, tile, stride):
            ti = np.full((tile, tile, 3), 255, dtype=np.uint8)       # pad white (background glass)
            tm = np.full((tile, tile), ignore_label, dtype=np.uint8)  # pad = ignore
            crop_i = img[y:y + tile, x:x + tile]
            crop_m = mask[y:y + tile, x:x + tile]
            ti[:crop_i.shape[0], :crop_i.shape[1]] = crop_i
            tm[:crop_m.shape[0], :crop_m.shape[1]] = crop_m
            yield x, y, ti, tm


def prepare(paths_cfg: dict, data_cfg: dict, limit: int | None = None) -> pd.DataFrame:
    root = Path(paths_cfg["bcss_root"])
    out = Path(paths_cfg["work_dir"])
    (out / "tiles/images").mkdir(parents=True, exist_ok=True)
    (out / "tiles/masks").mkdir(parents=True, exist_ok=True)

    factor = data_cfg["source_mpp"] / data_cfg["target_mpp"]
    tile, stride = data_cfg["tile_size"], data_cfg["stride"]
    ign = data_cfg["ignore_label"]
    classes = data_cfg["classes"]

    rois = index_bcss(root, data_cfg["test_tss"])
    if limit:
        rois = rois[:limit]
    rows = []
    for roi in tqdm(rois, desc="ROIs"):
        img = Image.open(roi.image_path).convert("RGB")
        msk = Image.open(roi.mask_path)
        assert img.size == msk.size, f"size mismatch {roi.name}"
        img, msk = resample_pair(img, msk, factor)
        img_np, msk_np = np.asarray(img), np.asarray(msk)
        for x, y, ti, tm in cut_tiles(img_np, msk_np, tile, stride, ign):
            valid = tm != ign                       # tile-keeping rule: annotated pixels
            vfrac = float(valid.mean())
            if vfrac < data_cfg["min_valid_frac"]:
                continue
            tid = f"{roi.name}__x{x}_y{y}"
            ip, mp = out / "tiles/images" / f"{tid}.png", out / "tiles/masks" / f"{tid}.png"
            Image.fromarray(ti).save(ip)
            Image.fromarray(tm).save(mp)
            row = dict(tile_id=tid, roi=roi.name, slide_id=roi.slide_id, tss=roi.tss,
                       split=roi.split, x=x, y=y, mpp=data_cfg["target_mpp"],
                       valid_frac=vfrac, image_path=str(ip), mask_path=str(mp))
            for cname, codes in classes.items():
                tgt, v = binary_target(tm, codes, data_cfg.get("ignore_labels", [ign]))
                row[f"frac_{cname}"] = float(tgt.sum() / max(v.sum(), 1))
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(out / "metadata.csv", index=False)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paths", default="configs/paths.local.yaml")
    ap.add_argument("--data", default="configs/data.yaml")
    ap.add_argument("--limit", type=int, default=None, help="only first N ROIs (debug)")
    a = ap.parse_args()
    df = prepare(yaml.safe_load(open(a.paths)), yaml.safe_load(open(a.data)), a.limit)
    print(df.groupby("split").agg(n_tiles=("tile_id", "size"), n_slides=("slide_id", "nunique")))
    for c in [c for c in df.columns if c.startswith("frac_")]:
        print(c, "tiles containing class:", int((df[c] > 0).sum()))


if __name__ == "__main__":
    main()

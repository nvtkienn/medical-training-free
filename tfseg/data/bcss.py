"""BCSS index: parse ROI filenames, assign official train/test split, map labels.

Filename format (from the official download repo):
    TCGA-<TSS>-<patient>-DX1_xmin<x>_ymin<y>_MPP-<mpp>.png
TSS = tissue source site (hospital). Official test split = TSS in {OL, LL, E2, EW, GM, S3}.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterable

import numpy as np

FNAME_RE = re.compile(
    r"^TCGA-(?P<tss>[A-Z0-9]{2})-(?P<patient>[A-Z0-9]{4})-(?P<slide>DX\d+)"
    r"_xmin(?P<xmin>\d+)_ymin(?P<ymin>\d+)_MPP-(?P<mpp>[\d.]+)\.png$"
)

DEFAULT_TEST_TSS = ("OL", "LL", "E2", "EW", "GM", "S3")


@dataclass(frozen=True)
class ROI:
    name: str          # filename stem
    slide_id: str      # TCGA-XX-YYYY-DXn  (one slide per patient in BCSS)
    tss: str
    xmin: int
    ymin: int
    mpp: float
    split: str         # "train" | "test"
    image_path: str
    mask_path: str

    def to_dict(self) -> dict:
        return asdict(self)


def parse_filename(fname: str) -> dict:
    m = FNAME_RE.match(Path(fname).name)
    if m is None:
        raise ValueError(f"Not a BCSS ROI filename: {fname}")
    d = m.groupdict()
    return {
        "slide_id": f"TCGA-{d['tss']}-{d['patient']}-{d['slide']}",
        "tss": d["tss"],
        "xmin": int(d["xmin"]),
        "ymin": int(d["ymin"]),
        "mpp": float(d["mpp"]),
    }


def split_of(tss: str, test_tss: Iterable[str] = DEFAULT_TEST_TSS) -> str:
    return "test" if tss in set(test_tss) else "train"


def index_bcss(root: str | Path, test_tss: Iterable[str] = DEFAULT_TEST_TSS,
               require_mask: bool = True) -> list[ROI]:
    """List ROIs that have both image and mask (download may still be in progress)."""
    root = Path(root)
    img_dir, mask_dir = root / "images", root / "masks"
    rois = []
    for p in sorted(img_dir.glob("*.png")):
        mp = mask_dir / p.name
        if require_mask and not mp.exists():
            continue
        info = parse_filename(p.name)
        rois.append(ROI(name=p.stem, split=split_of(info["tss"], test_tss),
                        image_path=str(p), mask_path=str(mp), **info))
    return rois


def binary_target(raw_mask: np.ndarray, class_codes: Iterable[int],
                  ignore_labels: int | Iterable[int] = (0, 7)) -> tuple[np.ndarray, np.ndarray]:
    """Raw BCSS codes -> (target bool mask, valid bool mask). valid=False on ignore labels
    (0 = outside_roi / padding, 7 = exclude)."""
    if isinstance(ignore_labels, (int, np.integer)):
        ignore_labels = [ignore_labels]
    target = np.isin(raw_mask, list(class_codes))
    valid = ~np.isin(raw_mask, list(ignore_labels))
    target &= valid
    return target, valid

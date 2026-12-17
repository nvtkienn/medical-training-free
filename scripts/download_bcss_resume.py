#!/usr/bin/env python3
"""Resumable + retrying wrapper around the official BCSS downloader.

The official download_crowdsource_dataset.py restarts from slide 1 and dies on any dropped
connection. This script reuses its setup (configs.py, API connection) but:
  - skips ROIs whose image AND mask already exist,
  - retries each request with backoff,
  - writes to a temp file then renames (no half-written PNGs).

Run with the same Python that has girder_client (the dataset repo's env):
    cd ../CrowdsourcingDataset-Amgadetal2019
    python ../medical/scripts/download_bcss_resume.py
"""
import csv
import os
import sys
import time

import numpy as np
import requests
from imageio import imwrite
from skimage.transform import resize

DATA_DIR = os.getcwd()
sys.path.insert(0, DATA_DIR)
import download_crowdsource_dataset as dl  # noqa: E402  (official script, reused)
from utils import get_image_from_htk_response, cf  # noqa: E402

RETRIES = 6


def with_retry(fn, what):
    for k in range(RETRIES):
        try:
            return fn()
        except Exception as e:  # network errors of requests / urllib3 / girder
            wait = min(60, 5 * 2 ** k)
            print(f"  ! {what}: {type(e).__name__}: {str(e)[:120]} -> retry {k + 1}/{RETRIES} in {wait}s")
            time.sleep(wait)
    raise RuntimeError(f"giving up on {what}")


def atomic_save(path, save_fn):
    tmp = path + ".part.png"
    save_fn(tmp)
    os.replace(tmp, path)


def main():
    dl.run_prepwork()
    mm = 0.001 * cf.MPP
    suffix = "MPP-%.4f" % cf.MPP
    with open(cf.ROIBOUNDSPATH, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r[""][:12] in cf.slide_list]
    done = skipped = 0
    for i, row in enumerate(rows, 1):
        xmin, ymin = int(float(row["xmin"])), int(float(row["ymin"]))
        fname = "%s_xmin%d_ymin%d_%s.png" % (row[""], xmin, ymin, suffix)
        ip = os.path.join(cf.savepaths["images"], fname)
        mp = os.path.join(cf.savepaths["masks"], fname)
        if os.path.exists(ip) and os.path.exists(mp):
            skipped += 1
            continue
        print(f"[{i}/{len(rows)}] {row[''][:12]}")
        slide_id = cf.slides[row[""][:12]]["_id"]
        q = "/item/%s/tiles/region?left=%d&right=%d&top=%d&bottom=%d&mm_x=%.4f&mm_y=%.4f" % (
            slide_id, xmin, int(float(row["xmax"])), ymin, int(float(row["ymax"])), mm, mm)
        rgb = with_retry(lambda: get_image_from_htk_response(cf.gc.get(q, jsonResp=False)), "image")
        mask = with_retry(lambda: np.uint8(get_image_from_htk_response(
            requests.get(row["mask_link"], timeout=300))), "mask")
        mask = np.uint8(resize(mask, output_shape=np.array(rgb).shape[:2], order=0,
                               preserve_range=True, anti_aliasing=False))
        atomic_save(ip, lambda p: rgb.save(p, format="PNG"))
        atomic_save(mp, lambda p: imwrite(p, mask, format="PNG"))
        done += 1
    print(f"DONE. downloaded {done}, already had {skipped}, total {len(rows)}")


if __name__ == "__main__":
    main()

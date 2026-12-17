"""Run one method on episode manifests and save predictions (evaluation is separate).

    python -m tfseg.run --method prototype --backbone mock \
        --episodes data/episodes/tumor_K1_seed0.json --paths configs/paths.local.yaml

Multi-GPU: launch one process per GPU with --shard i --num-shards N (see scripts/run_all.sh);
queries of every episode are split round-robin. Finished queries are skipped (resumable).

Output: <out_dir>/<method>/<episode>/pred/<query>.png   (0/255)
                                     /soft/<query>.npy   (uint8, 256x256, optional)
                                     /log_shard<i>.jsonl (time, gpu mem per query)
"""
from __future__ import annotations

import argparse
import glob
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image

from tfseg.data.bcss import binary_target
from tfseg.methods import build_method, NEEDS_SAM


def load_tile(row) -> tuple[np.ndarray, np.ndarray]:
    return (np.asarray(Image.open(row.image_path).convert("RGB")),
            np.asarray(Image.open(row.mask_path)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True)
    ap.add_argument("--episodes", nargs="+", required=True, help="json files or globs")
    ap.add_argument("--paths", default="configs/paths.local.yaml")
    ap.add_argument("--data", default="configs/data.yaml")
    ap.add_argument("--backbones", default="configs/backbones.yaml")
    ap.add_argument("--method-cfg", default=None)
    ap.add_argument("--backbone", default="dinov3", choices=["dinov3", "mock"])
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--no-soft", action="store_true")
    ap.add_argument("--limit-queries", type=int, default=None, help="debug")
    ap.add_argument("--tag", default=None, help="output subfolder name (default = method)")
    a = ap.parse_args()

    paths = yaml.safe_load(open(a.paths))
    data = yaml.safe_load(open(a.data))
    bb = yaml.safe_load(open(a.backbones))
    mcfg = yaml.safe_load(open(a.method_cfg or f"configs/methods/{a.method}.yaml"))
    meta = pd.read_csv(Path(paths["work_dir"]) / "metadata.csv").set_index("tile_id")

    from tfseg.backbones.dinov3 import build_encoder
    from tfseg.backbones.sam3 import build_sam
    enc = build_encoder(a.backbone, bb, paths, device=a.device, cache_dir=paths.get("cache_dir"))
    sam = build_sam(a.backbone, bb, device=a.device) if NEEDS_SAM[a.method] else None
    method = build_method(a.method, enc, sam, mcfg)

    files = sorted({f for p in a.episodes for f in glob.glob(p)})
    for ep_file in files:
        ep = json.loads(Path(ep_file).read_text())
        codes, ign = data["classes"][ep["cls"]], data.get("ignore_labels", [data["ignore_label"]])
        out = Path(paths["out_dir"]) / (a.tag or a.method) / Path(ep_file).stem
        (out / "pred").mkdir(parents=True, exist_ok=True)
        (out / "soft").mkdir(parents=True, exist_ok=True)
        (out / "config.json").write_text(json.dumps(dict(method=a.method, cfg=mcfg,
                                         backbone=a.backbone, episode=ep_file), indent=1))

        queries = ep["queries"][: a.limit_queries][a.shard::a.num_shards]
        todo = [q for q in queries if not (out / "pred" / f"{q}.png").exists()]
        print(f"[{a.method}] {Path(ep_file).stem}: {len(todo)}/{len(queries)} queries to run")
        if not todo:
            continue

        r_imgs, r_masks = [], []
        for rid in ep["references"]:
            img, raw = load_tile(meta.loc[rid])
            tgt, _ = binary_target(raw, codes, ign)
            r_imgs.append(img); r_masks.append(tgt)
        with torch.inference_mode():
            method.set_reference(r_imgs, r_masks, keys=ep["references"])

        log = open(out / f"log_shard{a.shard}.jsonl", "a")
        for q in todo:
            img, _ = load_tile(meta.loc[q])
            if a.device.startswith("cuda"):
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
            t0 = time.time()
            with torch.inference_mode():
                soft, pred = method.predict(img, key=q)
            if a.device.startswith("cuda"):
                torch.cuda.synchronize()
            dt = time.time() - t0
            Image.fromarray(pred.astype(np.uint8) * 255).save(out / "pred" / f"{q}.png")
            if soft is not None and not a.no_soft:
                s = Image.fromarray((np.clip(soft, 0, 1) * 255).astype(np.uint8)).resize(
                    (256, 256), Image.BILINEAR)
                np.save(out / "soft" / f"{q}.npy", np.asarray(s))
            mem = torch.cuda.max_memory_allocated() / 2**30 if a.device.startswith("cuda") else 0
            log.write(json.dumps(dict(query=q, sec=dt, gpu_gb=mem)) + "\n")
            log.flush()
        log.close()


if __name__ == "__main__":
    main()

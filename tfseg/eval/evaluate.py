"""Evaluate saved predictions of one or more runs.

    python -m tfseg.eval.evaluate --runs outputs/prototype/*  --paths configs/paths.local.yaml

Writes <run>/metrics.json (cumulative Dice/IoU, AUROC/AP if soft maps exist, mean sec/query,
peak GPU GB) and <run>/per_tile.csv.
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from PIL import Image

from tfseg.data.bcss import binary_target
from tfseg.eval.metrics import SegAccumulator


def evaluate_run(run: Path, meta: pd.DataFrame, data: dict) -> dict:
    cfg = json.loads((run / "config.json").read_text())
    ep = json.loads(Path(cfg["episode"]).read_text())
    codes, ign = data["classes"][ep["cls"]], data.get("ignore_labels", [data["ignore_label"]])
    acc, acc_lr = SegAccumulator(), SegAccumulator()
    missing = 0
    for q in ep["queries"]:
        pp = run / "pred" / f"{q}.png"
        if not pp.exists():
            missing += 1
            continue
        raw = np.asarray(Image.open(meta.loc[q, "mask_path"]))
        gt, valid = binary_target(raw, codes, ign)
        pred = np.asarray(Image.open(pp)) > 127
        acc.add(q, pred, gt, valid)
        sp = run / "soft" / f"{q}.npy"
        if sp.exists():   # AUROC/AP at 256x256 (soft maps are stored downsampled)
            soft = np.load(sp).astype(np.float32) / 255
            r = np.asarray(Image.fromarray(raw).resize(soft.shape[::-1], Image.NEAREST))
            g, v = binary_target(r, codes, ign)
            acc_lr.add(q, soft > 0.5, g, v, soft=soft, n_tiles_hint=len(ep["queries"]))
    res = acc.summary()
    lr = acc_lr.summary()
    if "auroc" in lr:
        res["auroc"], res["ap"] = lr["auroc"], lr["ap"]
    logs = [json.loads(l) for f in run.glob("log_shard*.jsonl") for l in open(f)]
    if logs:
        res["sec_per_query"] = float(np.mean([l["sec"] for l in logs]))
        res["peak_gpu_gb"] = float(np.max([l["gpu_gb"] for l in logs]))
    res.update(cls=ep["cls"], shots=ep["shots"], seed=ep["seed"], method=cfg["method"],
               missing=missing, queries_hash=ep["queries_hash"])
    (run / "metrics.json").write_text(json.dumps(res, indent=1))
    pd.DataFrame(acc.per_tile).to_csv(run / "per_tile.csv", index=False)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--paths", default="configs/paths.local.yaml")
    ap.add_argument("--data", default="configs/data.yaml")
    a = ap.parse_args()
    paths, data = yaml.safe_load(open(a.paths)), yaml.safe_load(open(a.data))
    meta = pd.read_csv(Path(paths["work_dir"]) / "metadata.csv").set_index("tile_id")
    for r in sorted({x for p in a.runs for x in glob.glob(p)}):
        if (Path(r) / "config.json").exists():
            res = evaluate_run(Path(r), meta, data)
            print(f"{r}: Dice={res['dice']:.4f} IoU={res['iou']:.4f} "
                  f"AUROC={res.get('auroc', float('nan')):.4f} missing={res['missing']}")


if __name__ == "__main__":
    main()

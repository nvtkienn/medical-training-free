"""Build episode manifests (survey section 4.4).

For each class and seed:
  - references: K tiles sampled from the TRAIN split, containing the class (>= ref_min_class_frac),
    each from a different slide.
  - queries: ALL test tiles (fixed across seeds / K / methods), including tiles without the class.
References never share a slide with any query (train/test are disjoint hospitals; asserted anyway).

Output: <episodes_dir>/<class>_K<k>_seed<s>.json
Usage:
    python -m tfseg.data.episodes --paths configs/paths.local.yaml --data configs/data.yaml
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


def sample_references(train: pd.DataFrame, cname: str, k: int, min_frac: float,
                      rng: np.random.Generator) -> list[str]:
    pool = train[train[f"frac_{cname}"] >= min_frac]
    slides = pool["slide_id"].unique()
    if len(slides) < k:
        raise ValueError(f"{cname}: only {len(slides)} train slides with frac>={min_frac}, need {k}")
    chosen_slides = rng.choice(np.sort(slides), size=k, replace=False)
    refs = []
    for s in chosen_slides:
        cand = pool[pool["slide_id"] == s]["tile_id"].sort_values().to_numpy()
        refs.append(str(rng.choice(cand)))
    return refs


def build_episode(meta: pd.DataFrame, cname: str, k: int, seed: int, min_frac: float,
                  keep_empty: bool = True) -> dict:
    train = meta[meta["split"] == "train"]
    test = meta[meta["split"] == "test"]
    if not keep_empty:
        test = test[test[f"frac_{cname}"] > 0]
    rng = np.random.default_rng(seed)
    refs = sample_references(train, cname, k, min_frac, rng)
    queries = test["tile_id"].sort_values().tolist()

    ref_slides = set(meta.set_index("tile_id").loc[refs, "slide_id"])
    q_slides = set(test["slide_id"])
    assert not ref_slides & q_slides, "reference shares a slide with a query"

    ep = dict(cls=cname, shots=k, seed=seed, references=refs, queries=queries)
    ep["queries_hash"] = hashlib.sha1("\n".join(queries).encode()).hexdigest()[:12]
    return ep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paths", default="configs/paths.local.yaml")
    ap.add_argument("--data", default="configs/data.yaml")
    ap.add_argument("--shots", type=int, nargs="*", default=None)
    a = ap.parse_args()
    paths, data = yaml.safe_load(open(a.paths)), yaml.safe_load(open(a.data))
    meta = pd.read_csv(Path(paths["work_dir"]) / "metadata.csv")
    out = Path(paths["episodes_dir"])
    out.mkdir(parents=True, exist_ok=True)
    ecfg = data["episodes"]
    shots = a.shots or [ecfg["shots"]]
    for cname in data["classes"]:
        for k in shots:
            for s in ecfg["seeds"]:
                ep = build_episode(meta, cname, k, s, ecfg["ref_min_class_frac"],
                                   ecfg["keep_empty_queries"])
                (out / f"{cname}_K{k}_seed{s}.json").write_text(json.dumps(ep, indent=1))
            print(f"{cname} K={k}: {len(ecfg['seeds'])} seeds, {len(ep['queries'])} queries "
                  f"(hash {ep['queries_hash']})")


if __name__ == "__main__":
    main()

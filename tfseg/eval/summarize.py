"""Aggregate metrics.json over seeds -> table (mean +- std), plus paired Wilcoxon signed-rank
tests across seeds between methods with Holm correction (survey section 4.6).

    python -m tfseg.eval.summarize --out-dir outputs --metric dice
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


def holm(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * pvals[i])
        adj[i] = min(1.0, running)
    return adj.tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="outputs")
    ap.add_argument("--metric", default="dice")
    a = ap.parse_args()
    rows = [json.loads(p.read_text()) | {"run": p.parent.parent.name}
            for p in Path(a.out_dir).glob("*/*/metrics.json")]
    if not rows:
        print("no metrics.json found - run tfseg.eval.evaluate first"); return
    df = pd.DataFrame(rows)
    cols = [c for c in ["dice", "iou", "auroc", "ap", "sec_per_query", "peak_gpu_gb"] if c in df]
    tab = df.groupby(["cls", "shots", "run"])[cols].agg(["mean", "std"]).round(4)
    print(tab.to_string())
    tab.to_csv(Path(a.out_dir) / "summary.csv")

    tests = []
    for (cls, k), g in df.groupby(["cls", "shots"]):
        piv = g.pivot_table(index="seed", columns="run", values=a.metric)
        for m1, m2 in itertools.combinations(piv.columns, 2):
            x = piv[[m1, m2]].dropna()
            if len(x) >= 5 and (x[m1] != x[m2]).any():
                p = wilcoxon(x[m1], x[m2]).pvalue
                tests.append(dict(cls=cls, shots=k, a=m1, b=m2, n=len(x),
                                  diff=float((x[m1] - x[m2]).mean()), p=float(p)))
    if tests:
        t = pd.DataFrame(tests)
        t["p_holm"] = holm(t["p"].tolist())
        print(t.round(4).to_string(index=False))
        t.to_csv(Path(a.out_dir) / f"wilcoxon_{a.metric}.csv", index=False)


if __name__ == "__main__":
    main()

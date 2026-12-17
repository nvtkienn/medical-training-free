"""Metrics (survey section 4.6).

Dice / IoU are CUMULATIVE over the whole test set (sum TP/FP/FN over all tiles, then divide),
because per-tile Dice is undefined for tiles without the class. Pixels with label 0 (outside ROI /
padding) are ignored. AUROC / AP are computed on soft maps over valid pixels (reservoir-subsampled).
"""
from __future__ import annotations

import numpy as np


def confusion(pred: np.ndarray, gt: np.ndarray, valid: np.ndarray) -> tuple[int, int, int]:
    pred, gt, valid = pred.astype(bool), gt.astype(bool), valid.astype(bool)
    tp = int((pred & gt & valid).sum())
    fp = int((pred & ~gt & valid).sum())
    fn = int((~pred & gt & valid).sum())
    return tp, fp, fn


def dice_iou(tp: int, fp: int, fn: int) -> tuple[float, float]:
    d = 2 * tp + fp + fn
    u = tp + fp + fn
    return (2 * tp / d if d else float("nan")), (tp / u if u else float("nan"))


class SegAccumulator:
    """Accumulates TP/FP/FN (and optional soft-map samples) across tiles."""

    def __init__(self, max_soft_samples: int = 2_000_000, seed: int = 0):
        self.tp = self.fp = self.fn = 0
        self.per_tile: list[dict] = []
        self._scores: list[np.ndarray] = []
        self._labels: list[np.ndarray] = []
        self._max = max_soft_samples
        self._rng = np.random.default_rng(seed)
        self._per_tile_budget = None

    def add(self, tile_id: str, pred: np.ndarray, gt: np.ndarray, valid: np.ndarray,
            soft: np.ndarray | None = None, n_tiles_hint: int = 1000):
        tp, fp, fn = confusion(pred, gt, valid)
        self.tp += tp; self.fp += fp; self.fn += fn
        d, j = dice_iou(tp, fp, fn)
        self.per_tile.append(dict(tile_id=tile_id, tp=tp, fp=fp, fn=fn, dice=d, iou=j,
                                  gt_frac=float(gt[valid].mean()) if valid.any() else 0.0))
        if soft is not None:
            if self._per_tile_budget is None:
                self._per_tile_budget = max(1000, self._max // max(n_tiles_hint, 1))
            s, l = soft[valid].ravel(), gt[valid].ravel()
            if s.size > self._per_tile_budget:
                idx = self._rng.choice(s.size, self._per_tile_budget, replace=False)
                s, l = s[idx], l[idx]
            self._scores.append(s.astype(np.float32)); self._labels.append(l.astype(bool))

    def summary(self) -> dict:
        d, j = dice_iou(self.tp, self.fp, self.fn)
        out = dict(dice=d, iou=j, tp=self.tp, fp=self.fp, fn=self.fn, n_tiles=len(self.per_tile))
        if self._scores:
            s, l = np.concatenate(self._scores), np.concatenate(self._labels)
            out["auroc"], out["ap"] = auroc(s, l), average_precision(s, l)
        return out


def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score
    if labels.all() or (~labels).all():
        return float("nan")
    return float(roc_auc_score(labels, scores))


def average_precision(scores: np.ndarray, labels: np.ndarray) -> float:
    from sklearn.metrics import average_precision_score
    if not labels.any():
        return float("nan")
    return float(average_precision_score(labels, scores))

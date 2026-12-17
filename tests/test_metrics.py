import math
import numpy as np

from tfseg.eval.metrics import confusion, dice_iou, SegAccumulator
from tfseg.eval.summarize import holm


def test_hand_computed():
    pred = np.array([[1, 1, 0], [0, 1, 0]], bool)
    gt = np.array([[1, 0, 0], [1, 1, 0]], bool)
    valid = np.ones_like(gt)
    assert confusion(pred, gt, valid) == (2, 1, 1)
    d, j = dice_iou(2, 1, 1)
    assert math.isclose(d, 4 / 6) and math.isclose(j, 2 / 4)


def test_ignore_label0():
    pred = np.array([[1, 1, 1]], bool)
    gt = np.array([[1, 0, 0]], bool)
    valid = np.array([[1, 1, 0]], bool)                # last pixel = label 0 -> ignored
    assert confusion(pred, gt, valid) == (1, 1, 0)


def test_cumulative_with_empty_tile():
    acc = SegAccumulator()
    v = np.ones((2, 2), bool)
    acc.add("a", np.array([[1, 0], [0, 0]], bool), np.array([[1, 0], [0, 0]], bool), v)
    acc.add("empty", np.array([[1, 1], [0, 0]], bool), np.zeros((2, 2), bool), v)  # FP on empty tile
    s = acc.summary()
    assert (s["tp"], s["fp"], s["fn"]) == (1, 2, 0)
    assert math.isclose(s["dice"], 2 / 4)
    assert math.isnan(acc.per_tile[1]["dice"]) is False   # 2*0/(0+2+0) = 0
    assert acc.per_tile[1]["dice"] == 0.0


def test_empty_everything_is_nan():
    d, j = dice_iou(0, 0, 0)
    assert math.isnan(d) and math.isnan(j)


def test_auroc_perfect():
    acc = SegAccumulator()
    gt = np.array([[1, 0], [1, 0]], bool)
    acc.add("a", gt, gt, np.ones_like(gt), soft=gt.astype(float) * 0.9 + 0.05)
    assert acc.summary()["auroc"] == 1.0


def test_holm():
    assert holm([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06]

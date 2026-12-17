"""Common interface + helpers shared by all methods.

    m = build_method(name, encoder, sam, cfg)
    m.set_reference([ref_img], [ref_mask], keys=[ref_id])   # K shots, uint8 HxWx3 / bool HxW
    soft, mask = m.predict(query_img, key=query_id)        # soft: float HxW in [0,1] or None
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


class Method:
    name = "base"
    needs_sam = True

    def __init__(self, encoder, sam=None, cfg: dict | None = None):
        self.enc = encoder
        self.sam = sam
        self.cfg = cfg or {}
        self.ref_imgs, self.ref_masks, self.ref_feats = [], [], []

    def set_reference(self, imgs: list[np.ndarray], masks: list[np.ndarray], keys=None):
        keys = keys or [None] * len(imgs)
        self.ref_imgs = list(imgs)
        self.ref_masks = [m.astype(bool) for m in masks]
        self.ref_feats = [self.enc(i, k) for i, k in zip(imgs, keys)]

    def predict(self, img: np.ndarray, key: str | None = None):
        raise NotImplementedError


# ---------------- helpers ----------------
def mask_to_grid(mask: np.ndarray, h: int, w: int, device) -> torch.Tensor:
    """bool HxW -> float (h, w) coverage fraction (area pooling)."""
    t = torch.from_numpy(mask.astype(np.float32))[None, None].to(device)
    return F.adaptive_avg_pool2d(t, (h, w))[0, 0]


def masked_prototype(feat: torch.Tensor, cov: torch.Tensor) -> torch.Tensor:
    """feat (C,h,w) normalized, cov (h,w) weights -> normalized (C,)"""
    w = cov.flatten()
    if w.sum() <= 0:
        return F.normalize(feat.flatten(1).mean(1), dim=0)
    p = (feat.flatten(1) * w).sum(1) / w.sum()
    return F.normalize(p, dim=0)


def upsample(x: torch.Tensor, H: int, W: int) -> np.ndarray:
    """(h,w) -> numpy (H,W) bilinear"""
    return F.interpolate(x[None, None].float(), (H, W), mode="bilinear",
                         align_corners=False)[0, 0].cpu().numpy()


def minmax(x):
    lo, hi = x.min(), x.max()
    return (x - lo) / (hi - lo + 1e-6)

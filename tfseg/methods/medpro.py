"""MedPro (training-free) ported to DINOv3 + SAM3. Original: third_party/MedPro/notebooks/infer_dino.py
and notebooks/dino_select.py

Faithful parts:
  1. Global view: [reference, query] as a 2-frame video; reference mask is the memory prompt;
     the tracker propagates to the query (SAM2 -> SAM3 tracker).
  2. Zoom-in view(s): crop ROI = bbox(reference mask) + padding, applied to BOTH images
     (assumes similar position), reference histogram-matched to the query (ismatched=True),
     propagate again, paste back.
  3. Prototypical assessment: fg/bg prototypes from the reference, each candidate mask gets
     score = cos(p_cand, fg) - cos(p_cand, bg); the best candidate is returned.
Deviations (see NOTES.md): DINOv2-base (HF, 224) -> shared DINOv3 feature; histogram matching is
per RGB channel (original data are replicated grayscale, same call); the 3D support-selection by
slice position ("ratio") is dropped (2D patches, K=1); padding rescaled 50 px@256 -> 200 px@1024.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from skimage.exposure import match_histograms

from tfseg.methods.base import Method


def get_roi_bbox_from_masks(masks_list, padding=50):
    ys0, ys1, xs0, xs1 = [], [], [], []
    for m in masks_list:
        c = np.where(m > 0)
        if len(c[0]):
            ys0.append(c[0].min()); ys1.append(c[0].max())
            xs0.append(c[1].min()); xs1.append(c[1].max())
    if not ys0:
        return None
    H, W = masks_list[0].shape[-2:]
    return (int(max(0, min(ys0) - padding)), int(min(H, max(ys1) + padding)),
            int(max(0, min(xs0) - padding)), int(min(W, max(xs1) + padding)))


class MedPro(Method):
    name = "medpro"

    def _protos(self, f, m):
        h, w = f.shape[-2:]
        mt = torch.as_tensor(m, dtype=torch.float32, device=f.device)[None, None]
        mf = F.interpolate(mt, (h, w), mode="nearest")[0, 0]
        fg = F.normalize((f * mf).sum((1, 2)) / (mf.sum() + 1e-6), dim=0)
        bg = F.normalize((f * (1 - mf)).sum((1, 2)) / ((1 - mf).sum() + 1e-6), dim=0)
        return fg, bg

    def predict(self, img, key=None):
        H, W = img.shape[:2]
        S = len(self.ref_imgs)
        # --- 1. global view ---
        g_logits = self.sam.propagate(self.ref_imgs + [img], self.ref_masks)
        cands = [(g_logits > 0)]
        cand_logits = [g_logits]
        # --- 2. zoom-in view(s) ---
        matched = [match_histograms(r, img, channel_axis=-1).clip(0, 255).astype(np.uint8)
                   for r in self.ref_imgs] if self.cfg.get("ismatched", True) else self.ref_imgs
        for pad in self.cfg.get("padding", [200]):
            roi = get_roi_bbox_from_masks(self.ref_masks, padding=pad)
            y1, y2, x1, x2 = roi if roi else (0, H, 0, W)
            crops = [r[y1:y2, x1:x2] for r in matched]
            q = img[y1:y2, x1:x2]
            cm = [m[y1:y2, x1:x2] for m in self.ref_masks]
            l_roi = self.sam.propagate(crops + [q], cm)
            full = np.full((H, W), -20.0, np.float32)
            full[y1:y2, x1:x2] = l_roi
            cands.append(full > 0)
            cand_logits.append(full)
        # --- 3. prototypical assessment (DinoSelector, reference = first shot as in original) ---
        fg, bg = self._protos(self.ref_feats[0], self.ref_masks[0])
        f = self.enc(img, key)
        h, w = f.shape[-2:]
        best, best_s = 0, -float("inf")
        for i, m in enumerate(cands):
            mt = torch.as_tensor(m, dtype=torch.float32, device=f.device)[None, None]
            ml = F.interpolate(mt, (h, w), mode="nearest")[0, 0]
            p = F.normalize((f * ml).sum((1, 2)) / (ml.sum() + 1e-6), dim=0)
            s = float((fg * p).sum() - (bg * p).sum())
            if s > best_s:
                best, best_s = i, s
        soft = 1 / (1 + np.exp(-np.clip(cand_logits[best], -30, 30)))
        return soft.astype(np.float32), cands[best].astype(bool)

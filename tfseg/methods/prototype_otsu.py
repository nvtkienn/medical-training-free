"""Floor baseline: masked-average DINOv3 prototype -> cosine map -> Otsu threshold. No SAM."""
from __future__ import annotations

import numpy as np
import torch
from skimage.filters import threshold_otsu

from tfseg.methods.base import Method, mask_to_grid, masked_prototype, upsample


class PrototypeOtsu(Method):
    name = "prototype"
    needs_sam = False

    def predict(self, img, key=None):
        f = self.enc(img, key)
        C, h, w = f.shape
        protos = [masked_prototype(rf, mask_to_grid(m, h, w, f.device))
                  for rf, m in zip(self.ref_feats, self.ref_masks)]
        proto = torch.nn.functional.normalize(torch.stack(protos).mean(0), dim=0)
        sim = torch.einsum("c,chw->hw", proto, f)
        soft = (upsample(sim, *img.shape[:2]) + 1) / 2
        thr = threshold_otsu(soft) if soft.max() > soft.min() else 1.0
        return soft.astype(np.float32), soft > thr

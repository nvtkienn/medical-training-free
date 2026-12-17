"""INSID3 - runs the ORIGINAL implementation (third_party/insid3/models/insid3.py) unchanged,
only plugging in the shared DINOv3 module. No SAM (by design of the method).

Uses: positional debiasing (SVD on a noise image), forward+backward matching, agglomerative
clustering (tau), seed + merge (merge_threshold), bilinear or CRF refinement.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from tfseg.methods.base import Method

_INSID3_DIR = Path(__file__).resolve().parents[2] / "third_party" / "insid3"


def _import_insid3():
    if str(_INSID3_DIR) not in sys.path:
        sys.path.insert(0, str(_INSID3_DIR))
    from models.insid3 import INSID3   # noqa: E402  (original code)
    return INSID3


class INSID3Wrapper(Method):
    name = "insid3"
    needs_sam = False

    def __init__(self, encoder, sam=None, cfg=None):
        super().__init__(encoder, sam, cfg)
        INSID3 = _import_insid3()
        c = self.cfg
        dino = encoder.model
        n_comp = int(c.get("svd_components", 500))
        dim = getattr(dino, "embed_dim", None)
        if dim is None:   # mock encoder: keep the projection non-degenerate
            dim = dino.proj.shape[1]
            n_comp = min(n_comp, dim // 4)
        refiner = c.get("mask_refiner", "bilinear")
        if refiner == "crf":
            try:
                import CRF  # noqa: F401
            except ImportError:
                warnings.warn("CRF package not found -> INSID3 falls back to bilinear refinement")
                refiner = "bilinear"
        self.refiner = refiner
        dev = encoder.device
        self.model = INSID3(encoder=dino, image_size=c.get("image_size", 1024),
                            svd_components=n_comp, tau=c.get("tau", 0.6),
                            merge_threshold=c.get("merge_threshold", 0.2),
                            mask_refiner=refiner, crf_size=c.get("crf_size", 640),
                            resize_to_orig_size=True, device=str(dev))

    def set_reference(self, imgs, masks, keys=None):
        self.ref_imgs = list(imgs)
        self.ref_masks = [m.astype(bool) for m in masks]

    @torch.no_grad()
    def predict(self, img, key=None):
        self.model.reset_state()
        for r, m in zip(self.ref_imgs, self.ref_masks):
            self.model.set_reference(Image.fromarray(r), torch.from_numpy(m))
        self.model.set_target(Image.fromarray(img))
        pred = self.model.segment()
        return None, pred.cpu().numpy().astype(bool)

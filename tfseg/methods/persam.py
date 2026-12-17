"""PerSAM (training-free) ported to DINOv3 + SAM3. Original: third_party/Personalize-SAM/persam.py

Faithful parts: masked-mean target embedding; cosine location map; 1 positive (argmax) +
1 negative (argmin) point; first prediction (single mask); cascaded post-refinement 1 (mask_input,
multimask, best score) and 2 (box of mask + mask_input, multimask, best score).
Target-guided attention (attn_sim) and target-semantic prompting (target_embedding) are
re-applied to the SAM3 decoder via tfseg/backbones/persam_hooks.py (same equations as the
patched SAM decoder in per_segment_anything; equivalence tested). As in the original, the
target embedding is the masked mean of the SEGMENTER's image embedding of the reference.
Deviation (see NOTES.md): the location prior / attn_sim use DINOv3 similarity instead of
SAM image-encoder similarity (shared-encoder setting of this benchmark).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from tfseg.methods.base import Method, mask_to_grid, upsample, minmax


def point_selection(sim: torch.Tensor, topk: int = 1):
    """Same as original: returns (x, y) pixel coords of top-k max (label 1) and min (label 0)."""
    h, w = sim.shape
    flat = sim.flatten()
    pos = flat.topk(topk)[1]
    neg = flat.topk(topk, largest=False)[1]
    to_xy = lambda idx: torch.stack([idx % w, idx // w], 1).cpu().numpy()
    return to_xy(pos), np.ones(topk, int), to_xy(neg), np.zeros(topk, int)


class PerSAM(Method):
    name = "persam"

    def set_reference(self, imgs, masks, keys=None):
        super().set_reference(imgs, masks, keys)
        self.target_embedding = None
        if self.cfg.get("target_semantic_prompting", True):
            embs = []
            for img, m in zip(self.ref_imgs, self.ref_masks):
                self.sam.set_image(img)
                e = self.sam.image_embedding()                         # (1, C, g, g)
                mg = F.interpolate(torch.from_numpy(m.astype(np.float32))[None, None].to(e.device),
                                   e.shape[-2:], mode="bilinear")[0, 0]
                sel = e[0].flatten(1)[:, mg.flatten() > 0]
                embs.append(sel.mean(1) if sel.shape[1] else e[0].flatten(1).mean(1))
            self.target_embedding = torch.stack(embs).mean(0)[None, None]   # (1, 1, C)

    def predict(self, img, key=None):
        f = self.enc(img, key)
        C, h, w = f.shape
        H, W = img.shape[:2]
        # target embedding: mean of reference features inside mask (original: mask>0 after bilinear)
        embs = []
        for rf, m in zip(self.ref_feats, self.ref_masks):
            cov = mask_to_grid(m, h, w, f.device)
            sel = rf.flatten(1)[:, cov.flatten() > 0]
            embs.append(sel.mean(1) if sel.shape[1] else rf.flatten(1).mean(1))
        t = torch.stack(embs).mean(0)
        t = t / t.norm()
        sim = torch.einsum("c,chw->hw", t, f)                  # cosine (features are normalized)
        sim_full = torch.from_numpy(upsample(sim, H, W))       # location prior at image size

        topk = self.cfg.get("topk", 1)
        pxy, pl, nxy, nl = point_selection(sim_full, topk)
        coords = np.concatenate([pxy, nxy], 0)
        labels = np.concatenate([pl, nl], 0)

        # target-guided attention map: standardize, resize to the decoder grid, sigmoid
        attn_sim = None
        if self.cfg.get("target_guided_attention", True):
            g = self.sam.decoder_grid
            z = (sim_full - sim_full.mean()) / sim_full.std()
            z = F.interpolate(z[None, None].float(), size=(g, g), mode="bilinear")
            attn_sim = z.sigmoid().unsqueeze(0).flatten(3).to(self.target_device())  # (1,1,1,g*g)

        self.sam.set_image(img)
        masks, scores, logits = self.sam.predict(point_coords=coords, point_labels=labels,
                                                 multimask_output=False, attn_sim=attn_sim,
                                                 target_embedding=self.target_embedding)
        best = 0
        if self.cfg.get("cascaded_refine", True):
            masks, scores, logits = self.sam.predict(
                point_coords=coords, point_labels=labels,
                mask_input=logits[best:best + 1], multimask_output=True)
            best = int(np.argmax(scores))
            ys, xs = np.nonzero(masks[best])
            if len(xs):
                box = np.array([xs.min(), ys.min(), xs.max(), ys.max()])
                masks, scores, logits = self.sam.predict(
                    point_coords=coords, point_labels=labels, box=box[None],
                    mask_input=logits[best:best + 1], multimask_output=True)
                best = int(np.argmax(scores))
        soft = minmax(sim_full.numpy()).astype(np.float32)
        return soft, masks[best].astype(bool)

    def target_device(self):
        return getattr(self.sam, "device", "cpu")

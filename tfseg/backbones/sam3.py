"""SAM3 wrapper with the two capabilities the baselines need.

1. Promptable image segmentation (SAM1-style task), replaces SAM / SAM-HQ in PerSAM & GF-SAM:
       set_image(img); predict(point_coords, point_labels, box, mask_input, multimask_output)
   -> SAM3 `build_sam3_image_model(enable_inst_interactivity=True)` + `Sam3Processor.set_image`
      + `model.predict_inst`.
2. Mask-memory propagation (SAM2 video task), replaces SAM2 in MedPro:
       propagate(frames, cond_masks) -> logits of the LAST frame
   -> the SAME model's tracker (`model.inst_interactive_predictor.model`, a Sam3TrackerPredictor
      loaded with the `tracker.*` weights) with `tracker.backbone = model.backbone`
      (as in examples/sam3_for_sam2_video_task_example.ipynb). Frames are fed from memory.

Text prompts are NOT used (H&E: no text, the reference image+mask is the prompt).
`MockSAM` gives a CPU stand-in for pipeline tests.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


class SAM3:
    def __init__(self, checkpoint: str | None = None, bpe_path: str | None = None,
                 device: str = "cuda"):
        from sam3 import build_sam3_image_model
        from sam3.model.sam3_image_processor import Sam3Processor

        self.device = device
        self.model = build_sam3_image_model(
            bpe_path=bpe_path, checkpoint_path=checkpoint,
            load_from_HF=checkpoint is None, enable_inst_interactivity=True, device=device)
        self.processor = Sam3Processor(self.model, device=device)
        self.tracker = self.model.inst_interactive_predictor.model
        self.tracker.backbone = self.model.backbone
        self._state = None
        self._hw = None

    # ---------- image (promptable) ----------
    @torch.no_grad()
    def set_image(self, img: np.ndarray):
        self._state = self.processor.set_image(Image.fromarray(img))
        self._hw = img.shape[:2]

    @property
    def decoder_grid(self) -> int:
        """Side of the decoder's image-embedding grid (1008 / 14 = 72 for SAM3)."""
        return self.tracker.sam_image_embedding_size

    @torch.no_grad()
    def image_embedding(self) -> torch.Tensor:
        """(1, 256, g, g) image embedding the mask decoder sees for the current image
        (same preparation as Sam3Image.predict_inst). Used for PerSAM's target embedding."""
        ip = self.model.inst_interactive_predictor
        bb = self._state["backbone_out"]["sam2_backbone_out"]
        _, vision_feats, _, _ = ip.model._prepare_backbone_features(bb)
        f = vision_feats[-1] + ip.model.no_mem_embed
        g = ip._bb_feat_sizes[-1]
        return f.permute(1, 2, 0).reshape(1, -1, *g).float()

    @torch.no_grad()
    def predict(self, point_coords=None, point_labels=None, box=None, mask_input=None,
                multimask_output=True, attn_sim=None, target_embedding=None):
        """Pixel coords (x, y) of the image given to set_image. Returns
        masks (C,H,W) bool, scores (C,), low-res logits (C,256,256).
        attn_sim / target_embedding: PerSAM decoder guidance (see persam_hooks.py)."""
        from tfseg.backbones.persam_hooks import persam_guidance
        transformer = self.tracker.sam_mask_decoder.transformer
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device != "cpu"), \
                persam_guidance(transformer, attn_sim, target_embedding):
            masks, scores, logits = self.model.predict_inst(
                self._state,
                point_coords=None if point_coords is None else np.asarray(point_coords, np.float32),
                point_labels=None if point_labels is None else np.asarray(point_labels, np.int32),
                box=None if box is None else np.asarray(box, np.float32),
                mask_input=mask_input,
                multimask_output=multimask_output,
            )
        return masks > 0, scores, logits

    # ---------- video (mask memory) ----------
    @torch.no_grad()
    def propagate(self, frames: list[np.ndarray], cond_masks: list[np.ndarray]) -> np.ndarray:
        """frames[:len(cond_masks)] get mask prompts; returns float logits (H,W) of frames[-1]
        at its original resolution."""
        tr = self.tracker
        H, W = frames[-1].shape[:2]
        size = tr.image_size
        imgs = []
        for f in frames:
            x = torch.from_numpy(np.ascontiguousarray(f)).permute(2, 0, 1)[None].float() / 255.0
            x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)[0]
            imgs.append((x - 0.5) / 0.5)          # io_utils: img_mean=img_std=0.5
        state = tr.init_state(video_height=H, video_width=W, num_frames=len(frames))
        state["images"] = torch.stack(imgs).half()
        for j, m in enumerate(cond_masks):
            tr.add_new_mask(state, frame_idx=j, obj_id=1, mask=torch.from_numpy(m.astype(bool)))
        out = None
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device != "cpu"):
            for fidx, _, _, video_res_masks, _ in tr.propagate_in_video(
                    state, start_frame_idx=len(cond_masks), max_frame_num_to_track=len(frames),
                    reverse=False, tqdm_disable=True, propagate_preflight=True):
                if fidx == len(frames) - 1:
                    out = video_res_masks[0, 0].float().cpu().numpy()
        return out


class MockSAM:
    """CPU stand-in: positive points grow a colour-similar region, box clips it,
    mask_input is upsampled. propagate() returns the first condition mask. Tests only."""

    def __init__(self, *a, **k):
        self.img = None

    def set_image(self, img):
        self.img = img.astype(np.float32) / 255.0

    def _region(self, p):
        x, y = int(p[0]), int(p[1])
        c = self.img[y, x]
        d = np.linalg.norm(self.img - c, axis=-1)
        return d < 0.15

    decoder_grid = 64

    def image_embedding(self):
        x = torch.from_numpy(self.img).permute(2, 0, 1)[None]
        f = F.adaptive_avg_pool2d(x, self.decoder_grid)
        return torch.cat([f] * 8, 1)[:, :24].float()       # (1, 24, g, g) stand-in

    def predict(self, point_coords=None, point_labels=None, box=None, mask_input=None,
                multimask_output=True, attn_sim=None, target_embedding=None):
        H, W = self.img.shape[:2]
        m = np.zeros((H, W), bool)
        if mask_input is not None:
            ml = torch.from_numpy(np.asarray(mask_input)[None].astype(np.float32))
            m |= F.interpolate(ml, (H, W), mode="bilinear")[0, 0].numpy() > 0
        if point_coords is not None:
            for p, l in zip(point_coords, point_labels):
                if l == 1:
                    m |= self._region(p)
        if box is not None:
            b = np.asarray(box).reshape(-1).astype(int)
            clip = np.zeros_like(m); clip[b[1]:b[3] + 1, b[0]:b[2] + 1] = True
            m &= clip
        logits = F.interpolate(torch.from_numpy(m[None, None].astype(np.float32) * 2 - 1),
                               (256, 256), mode="bilinear")[0].numpy()
        n = 3 if multimask_output else 1
        return np.repeat(m[None], n, 0), np.linspace(0.9, 0.7, n), np.repeat(logits, n, 0)

    def propagate(self, frames, cond_masks):
        H, W = frames[-1].shape[:2]
        m = np.asarray(Image.fromarray(cond_masks[0].astype(np.uint8)).resize((W, H), Image.NEAREST))
        return m.astype(np.float32) * 2 - 1


def build_sam(kind: str, cfg: dict | None = None, device="cuda"):
    if kind == "mock":
        return MockSAM()
    c = cfg["sam3"]
    return SAM3(checkpoint=c.get("checkpoint"), bpe_path=c.get("bpe_path"), device=device)

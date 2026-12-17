"""DINOv3 dense features, shared by all methods.

All methods use the SAME feature: last-layer patch tokens after the final norm
(`get_intermediate_layers(n=1, reshape=True, norm=True)`), as in INSID3. ViT-L/16 at 1024 px
-> 64x64 grid. Register / CLS tokens are excluded by get_intermediate_layers.

`MockEncoder` mimics the same interface on CPU (color/texture statistics + fixed random
projection) so the whole pipeline can be tested on a laptop without weights.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def to_tensor(img: np.ndarray, size: int, device) -> torch.Tensor:
    """uint8 HxWx3 -> normalized 1x3xSxS float tensor."""
    x = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1)[None].float().div(255)
    if x.shape[-1] != size or x.shape[-2] != size:
        x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
    mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    return ((x - mean) / std).to(device)


class DenseEncoder:
    """Wraps a DINOv3-like module exposing get_intermediate_layers(x, n, reshape, norm)."""

    def __init__(self, model: nn.Module, image_size: int = 1024, device="cuda",
                 cache_dir: str | None = None, tag: str = "dinov3"):
        self.model = model.eval()
        self.image_size = image_size
        self.device = device
        self.patch_size = getattr(model, "patch_size", 16)
        self.cache_dir = Path(cache_dir) / tag if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    @property
    def grid(self) -> int:
        return self.image_size // self.patch_size

    @torch.no_grad()
    def __call__(self, img: np.ndarray, key: str | None = None) -> torch.Tensor:
        """Returns L2-normalized features (C, h, w) on self.device (float32)."""
        cp = None
        if self.cache_dir is not None and key is not None:
            cp = self.cache_dir / f"{hashlib.md5(key.encode()).hexdigest()}_{self.image_size}.pt"
            if cp.exists():
                return torch.load(cp, map_location=self.device).float()
        x = to_tensor(img, self.image_size, self.device)
        if x.is_cuda:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                f = self.model.get_intermediate_layers(x, n=1, reshape=True, norm=True)[0]
        else:
            f = self.model.get_intermediate_layers(x, n=1, reshape=True, norm=True)[0]
        f = F.normalize(f[0].float(), dim=0)
        if cp is not None:
            tmp = cp.with_suffix(f".tmp{os.getpid()}")   # atomic: 8 shards may write the same ref
            torch.save(f.half().cpu(), tmp)
            os.replace(tmp, cp)
            f = f.half().float()   # identical values whether cached or not
        return f


def load_dinov3(repo_dir: str, hub_name: str, weights: str, device="cuda") -> nn.Module:
    m = torch.hub.load(repo_dir, hub_name, source="local", weights=weights)
    return m.to(device).eval()


class MockDINO(nn.Module):
    """CPU stand-in with the DINOv3 call signature. Features = local RGB mean/std + gradient
    energy per 16x16 patch, lifted by a fixed random projection. Only for pipeline tests."""

    def __init__(self, dim: int = 64, patch_size: int = 16, seed: int = 0):
        super().__init__()
        self.patch_size = patch_size
        g = torch.Generator().manual_seed(seed)
        self.register_buffer("proj", torch.randn(9, dim, generator=g))

    def get_intermediate_layers(self, x, n=1, reshape=True, norm=True, **kw):
        p = self.patch_size
        mu = F.avg_pool2d(x, p)
        sd = (F.avg_pool2d(x ** 2, p) - mu ** 2).clamp_min(0).sqrt()
        gx = (x[..., :, 1:] - x[..., :, :-1]).abs()
        gx = F.pad(gx, (0, 1))
        ge = F.avg_pool2d(gx, p)
        feats = torch.cat([mu, sd, ge], 1)                      # B,9,h,w
        out = torch.einsum("bchw,cd->bdhw", feats, self.proj)
        return (out,)


def build_encoder(kind: str, cfg: dict | None = None, paths: dict | None = None,
                  device="cuda", cache_dir=None) -> DenseEncoder:
    if kind == "mock":
        return DenseEncoder(MockDINO(), image_size=1024, device="cpu", cache_dir=None, tag="mock")
    c = cfg["dinov3"]
    model = load_dinov3(paths["dinov3_repo"], c["hub_name"], c["weights"], device)
    return DenseEncoder(model, image_size=c["image_size"], device=device, cache_dir=cache_dir,
                        tag=c["hub_name"])

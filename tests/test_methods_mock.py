"""Smoke test: every method runs end-to-end on CPU with mock DINO / mock SAM."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from tfseg.backbones.dinov3 import build_encoder
from tfseg.backbones.sam3 import build_sam
from tfseg.methods import build_method


def synth(seed, size=256):
    rng = np.random.default_rng(seed)
    img = np.full((size, size, 3), (230, 200, 220), np.uint8)       # pink "stroma"
    m = np.zeros((size, size), bool)
    y, x = rng.integers(40, size - 120, 2)
    m[y:y + 90, x:x + 90] = True
    img[m] = (90, 40, 140)                                           # purple "tumor"
    img = np.clip(img + rng.normal(0, 5, img.shape), 0, 255).astype(np.uint8)
    return img, m


@pytest.mark.parametrize("name,cfg", [
    ("prototype", {}),
    ("persam", {"topk": 1, "cascaded_refine": True}),
    ("gfsam", {"max_points": 16}),
    ("medpro", {"padding": [20], "ismatched": True}),
    ("insid3", {"image_size": 256, "svd_components": 500, "tau": 0.6, "merge_threshold": 0.2,
                "mask_refiner": "bilinear"}),
])
def test_method_runs(name, cfg):
    enc = build_encoder("mock")
    enc.image_size = 256
    sam = build_sam("mock")
    m = build_method(name, enc, sam, cfg)
    ri, rm = synth(0)
    qi, qm = synth(1)
    m.set_reference([ri], [rm])
    soft, pred = m.predict(qi)
    assert pred.shape == qm.shape and pred.dtype == bool
    if soft is not None:
        assert soft.shape == qm.shape
    if name in ("prototype", "persam"):   # easy synthetic case: should find the purple square
        inter = (pred & qm).sum(); dice = 2 * inter / (pred.sum() + qm.sum())
        assert dice > 0.7, dice


def test_feature_cache_roundtrip(tmp_path):
    from tfseg.backbones.dinov3 import DenseEncoder, MockDINO
    enc = DenseEncoder(MockDINO(), image_size=256, device="cpu", cache_dir=str(tmp_path))
    img, _ = synth(0)
    f1 = enc(img, "tile_a")          # computed + written
    f2 = enc(img, "tile_a")          # read back from cache
    assert f1.dtype == f2.dtype == torch.float32
    assert torch.equal(f1, f2)
    m = build_method("prototype", enc, None, {})
    m.set_reference([img], [synth(0)[1]], keys=["tile_a"])
    m.predict(synth(1)[0], key="tile_b")   # mixes cached + fresh features
    m.predict(synth(1)[0], key="tile_b")

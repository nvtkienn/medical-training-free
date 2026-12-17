"""persam_hooks must reproduce Personalize-SAM's patched TwoWayTransformer exactly."""
import functools
import importlib.util
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from tfseg.backbones.persam_hooks import persam_guidance

ROOT = Path(__file__).resolve().parents[1] / "third_party/Personalize-SAM/per_segment_anything/modeling"


def original_transformer():
    import sys, types
    pkg = types.ModuleType("psam"); pkg.__path__ = [str(ROOT)]
    sys.modules["psam"] = pkg
    for n in ["common", "transformer"]:
        spec = importlib.util.spec_from_file_location(f"psam.{n}", ROOT / f"{n}.py")
        m = importlib.util.module_from_spec(spec); sys.modules[f"psam.{n}"] = m
        spec.loader.exec_module(m)
    return sys.modules["psam.transformer"].TwoWayTransformer


@pytest.mark.parametrize("use_attn,use_te", [(True, True), (True, False), (False, True)])
def test_hooks_match_original(use_attn, use_te):
    torch.manual_seed(0)
    TWT = original_transformer()
    t = TWT(depth=2, embedding_dim=32, num_heads=4, mlp_dim=64).eval()
    B, C, g, N = 1, 32, 8, 7
    img, pe = torch.randn(B, C, g, g), torch.randn(B, C, g, g)
    pts = torch.randn(B, N, C)
    attn_sim = torch.rand(1, 1, 1, g * g) if use_attn else None
    te = torch.randn(1, 1, C) if use_te else None
    with torch.no_grad():
        q_ref, k_ref = t(img, pe, pts.clone(), attn_sim, te)       # original patched code
        # SAM3-style blocks have no attn_sim argument: emulate by defaulting it to None
        for layer in t.layers:
            layer.forward = functools.partial(type(layer).forward, layer, attn_sim=None)
        with persam_guidance(t, attn_sim, te):
            q, k = t(img, pe, pts.clone(), None, None)
        q0, _ = t(img, pe, pts.clone(), None, None)                # hooks removed afterwards
    assert torch.allclose(q, q_ref, atol=1e-5) and torch.allclose(k, k_ref, atol=1e-5)
    assert not torch.allclose(q0, q_ref, atol=1e-3)

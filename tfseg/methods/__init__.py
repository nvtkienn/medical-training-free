"""Method registry."""
from __future__ import annotations


def build_method(name: str, encoder, sam, cfg: dict):
    if name == "prototype":
        from tfseg.methods.prototype_otsu import PrototypeOtsu as M
    elif name == "persam":
        from tfseg.methods.persam import PerSAM as M
    elif name == "gfsam":
        from tfseg.methods.gfsam import GFSAM as M
    elif name == "medpro":
        from tfseg.methods.medpro import MedPro as M
    elif name == "insid3":
        from tfseg.methods.insid3 import INSID3Wrapper as M
    else:
        raise ValueError(f"unknown method {name}")
    return M(encoder, sam, cfg)


NEEDS_SAM = {"prototype": False, "insid3": False, "persam": True, "gfsam": True, "medpro": True}

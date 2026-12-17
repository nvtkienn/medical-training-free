import pandas as pd
import pytest

from tfseg.data.episodes import build_episode


def make_meta():
    rows = []
    for s in range(6):                                  # 6 train slides
        for t in range(3):
            rows.append(dict(tile_id=f"tr{s}_{t}", slide_id=f"TCGA-A{s}-0000-DX1", split="train",
                             frac_tumor=0.3 if t else 0.0, frac_stroma=0.5))
    for s in range(2):                                  # 2 test slides
        for t in range(4):
            rows.append(dict(tile_id=f"te{s}_{t}", slide_id=f"TCGA-OL-000{s}-DX1", split="test",
                             frac_tumor=0.0 if t == 0 else 0.4, frac_stroma=0.2))
    return pd.DataFrame(rows)


def test_no_leak_and_fixed_queries():
    meta = make_meta()
    hashes = set()
    for seed in range(10):
        ep = build_episode(meta, "tumor", 3, seed, 0.1)
        refs = meta.set_index("tile_id").loc[ep["references"]]
        assert (refs["split"] == "train").all()
        assert (refs["frac_tumor"] >= 0.1).all()
        assert refs["slide_id"].nunique() == 3          # K refs from distinct slides
        assert not set(refs["slide_id"]) & set(meta[meta.split == "test"].slide_id)
        assert len(ep["queries"]) == 8                  # empty tiles kept
        hashes.add(ep["queries_hash"])
    assert len(hashes) == 1                             # same test set for every seed


def test_seed_determinism():
    meta = make_meta()
    assert build_episode(meta, "tumor", 1, 3, 0.1) == build_episode(meta, "tumor", 1, 3, 0.1)


def test_not_enough_slides():
    with pytest.raises(ValueError):
        build_episode(make_meta(), "tumor", 7, 0, 0.1)

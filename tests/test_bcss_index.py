import numpy as np
import pytest
from PIL import Image

from tfseg.data.bcss import parse_filename, split_of, binary_target
from tfseg.data.prepare_patches import tile_starts, resample_pair, cut_tiles


def test_parse_filename():
    d = parse_filename("TCGA-A1-A0SK-DX1_xmin45749_ymin25055_MPP-0.2500.png")
    assert d == dict(slide_id="TCGA-A1-A0SK-DX1", tss="A1", xmin=45749, ymin=25055, mpp=0.25)
    assert parse_filename("/x/y/TCGA-OL-A5RW-DX1_xmin1_ymin2_MPP-0.2500.png")["tss"] == "OL"
    with pytest.raises(ValueError):
        parse_filename("foo.png")


def test_split():
    for t in ["OL", "LL", "E2", "EW", "GM", "S3"]:
        assert split_of(t) == "test"
    assert split_of("A1") == "train"


def test_binary_target_ignores_label0():
    raw = np.array([[0, 1, 2], [1, 3, 0]], np.uint8)
    tgt, valid = binary_target(raw, [1], 0)
    assert tgt.tolist() == [[False, True, False], [True, False, False]]
    assert valid.tolist() == [[False, True, True], [True, True, False]]
    raw7 = np.array([[7, 1, 2]], np.uint8)
    tgt, valid = binary_target(raw7, [1, 7], [0, 7])         # exclude is never target
    assert tgt.tolist() == [[False, True, False]] and valid.tolist() == [[False, True, True]]


def test_tile_starts():
    assert tile_starts(1024, 1024, 1024) == [0]
    assert tile_starts(500, 1024, 1024) == [0]
    assert tile_starts(2500, 1024, 1024) == [0, 1024, 2048]   # padded, no overlap
    assert tile_starts(2048, 1024, 1024) == [0, 1024]


def test_resample_ratio_and_mask_codes():
    img = Image.fromarray(np.zeros((400, 800, 3), np.uint8))
    m = np.zeros((400, 800), np.uint8); m[:, 400:] = 7
    ri, rm = resample_pair(img, Image.fromarray(m), 0.25 / 0.5)
    assert ri.size == (400, 200) and rm.size == (400, 200)
    assert set(np.unique(np.asarray(rm))) == {0, 7}       # nearest keeps raw codes


def test_cut_tiles_pads_with_ignore():
    img = np.zeros((300, 500, 3), np.uint8); m = np.ones((300, 500), np.uint8)
    tiles = list(cut_tiles(img, m, 512, 512, ignore_label=0))
    assert len(tiles) == 1
    _, _, ti, tm = tiles[0]
    assert tm.shape == (512, 512) and tm[:300, :500].all() and not tm[300:].any()

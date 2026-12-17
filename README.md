# medical: one-shot training-free tissue segmentation on H&E (BCSS)

Reproduction of 4 baselines plus a floor baseline, all on **DINOv3 + SAM3**, under the protocol of `docs/SURVEY_TrainFreePatho.md` §4.

| Method | Type | Uses |
|---|---|---|
| `prototype` | floor: prototype → cosine → Otsu | DINOv3 |
| `insid3` | INSID3 (original code, unchanged) | DINOv3 (+CRF) |
| `persam` | PerSAM, training-free | DINOv3 + SAM3 |
| `gfsam` | GF-SAM | DINOv3 + SAM3 |
| `medpro` | MedPro: dual-view propagation + prototype selection | DINOv3 + SAM3 tracker |

What was changed when porting each method is listed in [tfseg/methods/NOTES.md](tfseg/methods/NOTES.md). The original repos are pinned as submodules in `third_party/`.

## Layout
```
configs/   paths.{local,server}.yaml, data.yaml (protocol), backbones.yaml, methods/*.yaml
tfseg/     data/ (bcss index, tiling, episodes) · backbones/ (dinov3, sam3, mocks) · methods/ · eval/ · run.py
scripts/   prepare_bcss.sh, make_episodes.sh, run_all.sh, download_bcss_resume.py
tests/     pytest (CPU only)
```

## Protocol (configs/data.yaml)
- **Data:** BCSS, 151 ROIs at 0.25 µm/px, resampled to **0.5 µm/px** and cut into **1024 px** tiles.
  - Tiles lie on a regular grid **without overlap**; the last tile of a row or column is padded with label 0. With overlap, test pixels would be counted twice in the cumulative Dice.
  - Tiles with less than 10% annotated pixels are dropped. This keeps 98% of the annotated test area; a 50% threshold lost 20%.
  - Labels **0 (outside_roi) and 7 (exclude)** are "ignore" and are never counted. Label 7 is 2.3% of pixels.
  - Why 0.5 and not 1.0: at 1.0 µm/px the median ROI is about 950×770 px, smaller than one tile.
- **Split:** test = TSS {OL, LL, E2, EW, GM, S3}; train = reference pool.
- **Episodes:** per class (tumor, stroma) and per seed (10 seeds):
  - K reference tiles from **train**, from distinct slides, each containing at least 10% of the class.
  - The query set is **all** test tiles, including tiles without the class.
  - The query set is the same for every seed and every method (`queries_hash`).
- **Metrics:**
  - cumulative Dice/IoU over the test set;
  - AUROC/AP from soft maps;
  - sec/query and peak GPU memory;
  - Wilcoxon over seeds with Holm correction.

## Local (Mac, CPU): data + tests + mock run
```bash
uv venv --python 3.11 .venv && uv pip install --python .venv/bin/python -r requirements.txt torch torchvision einops pycocotools
git submodule update --init
.venv/bin/python -m pytest                    # 20 tests, includes all methods with mock DINO/SAM
bash scripts/prepare_bcss.sh                  # -> data/bcss_mpp0.5/
bash scripts/make_episodes.sh                 # needs test-hospital ROIs to be downloaded
.venv/bin/python -m tfseg.run --method prototype --backbone mock --episodes "data/episodes/tumor_K1_seed0.json" --limit-queries 5
```

**Downloading BCSS:** the official downloader restarts from slide 1 when the connection drops. Use the resumable wrapper instead, run with the Python env that has `girder_client`:
```bash
cd ../CrowdsourcingDataset-Amgadetal2019 && python ../medical/scripts/download_bcss_resume.py
```

## Server (8×H100)
```bash
git clone --recursive <this repo> && cd medical
pip install -r requirements-gpu.txt
git clone https://github.com/facebookresearch/sam3 && pip install -e sam3     # needs HF access to facebook/sam3
git clone https://github.com/facebookresearch/dinov3                         # + download ViT-L/16 weights
# optional for INSID3 CRF: see third_party/insid3/README.md
cp configs/paths.server.yaml configs/paths.server.local.yaml   # fill paths; set weights in configs/backbones.yaml
bash scripts/prepare_bcss.sh configs/paths.server.local.yaml
bash scripts/make_episodes.sh configs/paths.server.local.yaml
bash scripts/run_all.sh configs/paths.server.local.yaml "prototype insid3 persam gfsam medpro" 8
```

Before the full run, do these smoke tests:
1. An episode with query = reference should give Dice close to 1. This also checks the SAM3 tracker for MedPro.
2. Run with `--limit-queries 20` per method and look at the predicted masks.
3. Then run all 5 methods × 2 classes × 10 seeds.

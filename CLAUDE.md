# CLAUDE.md: project context for `medical/`

## Goal
This repo benchmarks **one-shot training-free segmentation of tissue regions on H&E patches**. Given one reference patch with its mask for a class, the method segments that class in a query patch. Classes run first: **tumor** and **stroma**.

The research plan is in `../docs/SURVEY_TrainFreePatho.md` (RQ1–3, protocol §4). Step 1, which is this repo: reproduce 4 baselines under one protocol on BCSS.
- **Code** is written locally on a Mac without a GPU.
- **Runs** happen on a server with 8×H100.
- **Data and weights** never go into git; only their paths in the config.

## Baselines (decided with the user, do not change without asking)
All methods share **DINOv3 ViT-L/16 (1024 px → 64×64) + SAM3**. Text prompts are never used.

| Name | File | Notes |
|---|---|---|
| `prototype` | `tfseg/methods/prototype_otsu.py` | Floor baseline: masked prototype → cosine → Otsu. No SAM. |
| `insid3` | `tfseg/methods/insid3.py` | Runs the **original** `third_party/insid3` code unchanged, with the shared DINOv3 and CRF refiner. No SAM by design. |
| `persam` | `tfseg/methods/persam.py` | Full training-free PerSAM. Its 2 decoder modules are re-applied to SAM3 through `tfseg/backbones/persam_hooks.py`, tested equal to the original. |
| `gfsam` | `tfseg/methods/gfsam.py` | Line-by-line port of `GFSAM.py`. `max_points=383` keeps the original point density on the 64×64 grid. |
| `medpro` | `tfseg/methods/medpro.py` | Global and zoom-in propagation with the SAM3 tracker, plus the DINO prototype selector. |

**Every deviation from the original code must be recorded in `tfseg/methods/NOTES.md`.** Port faithfully; do not "improve" a baseline. Fixing a method's weakness on H&E makes it a new method, not a baseline (for example MedPro's zoom-in, which assumes a fixed object position).

## Layout
```
configs/   paths.local.yaml | paths.server.yaml (template) | data.yaml (protocol) | backbones.yaml | methods/*.yaml
tfseg/data/       bcss.py (index, split, binary_target) · prepare_patches.py · episodes.py
tfseg/backbones/  dinov3.py (DenseEncoder + feature cache + MockDINO) · sam3.py (SAM3 + MockSAM) · persam_hooks.py
tfseg/methods/    base.py (interface) · 5 methods · NOTES.md
tfseg/eval/       metrics.py · evaluate.py · summarize.py (Wilcoxon + Holm)
tfseg/run.py      predict only, sharded across GPUs, resumable
scripts/          prepare_bcss.sh · make_episodes.sh · run_all.sh · download_bcss_resume.py
third_party/      submodules pinned to the original repos (reference only): insid3, GF-SAM, Personalize-SAM, MedPro
```
Method interface: `set_reference(imgs, masks, keys)`, then `predict(img, key) -> (soft HxW in [0,1] or None, bool mask HxW)`.

## Data and protocol (configs/data.yaml)
**Source:** BCSS, 151 ROIs at 0.25 µm/px, in `../CrowdsourcingDataset-Amgadetal2019/{images,masks}`.
- That repo's `configs.py` holds an API key. **Never copy it here or commit it.**

**Tiling:** resample to **0.5 µm/px** and cut **1024 px** tiles.
- Tiles lie on a grid with **no overlap**; the last tile is padded with label 0. Overlap would double-count test pixels.
- Tiles with less than 10% annotated pixels are dropped.
- Why 0.5 and not 1.0: at 1.0 µm/px the median ROI is about 950×770 px, smaller than one tile.

**Ignore labels: 0 (`outside_roi`, also padding) and 7 (`exclude`)** never count in metrics.
- Label 0 is "don't care" per the BCSS README.
- Label 7 marks blur, lumen and other excluded regions. Ignoring it is our choice; state it in the paper.

**Classes:** tumor = [1], stroma = [2].
- Still to verify against the official BCSS grouping: whether tumor should also include dcis (20) and angioinvasion (19), about 0.08% of pixels.

**Split** by hospital: test = TSS {OL, LL, E2, EW, GM, S3}, train = reference pool.
- Current data: test 211 tiles / 45 slides; train 549 tiles / 106 slides.

**Episodes:** per class × seed (10 seeds), K=1.
- References come from **train**, from distinct slides, each containing at least 10% of the class.
- Queries are **all** test tiles, including tiles without the class.
- The query set is the same for every seed and every method (`queries_hash`).

**Metrics:**
- Dice/IoU **cumulative** over the test set (sum TP/FP/FN first).
- AUROC/AP on soft maps stored at 256×256.
- sec/query and peak GPU memory.
- Wilcoxon across seeds with Holm correction.

## Commands
```bash
# local (CPU)
.venv/bin/python -m pytest                       # 24 tests; all methods run with mock DINO/SAM
bash scripts/prepare_bcss.sh                     # -> data/bcss_mpp0.5/{tiles,metadata.csv}
bash scripts/make_episodes.sh                    # -> data/episodes/<cls>_K1_seed<s>.json
.venv/bin/python -m tfseg.run --method gfsam --backbone mock --episodes data/episodes/tumor_K1_seed0.json --limit-queries 3
# server
bash scripts/run_all.sh configs/paths.server.local.yaml "prototype insid3 persam gfsam medpro" 8
```
Local venv: `uv venv --python 3.11 .venv`. Homebrew python3.14 venv is broken. CPU torch is installed for the mock tests.

The BCSS downloader in the dataset repo cannot resume. Use `scripts/download_bcss_resume.py`, run from the dataset dir with the anaconda Python that has `girder_client`.

## Gotchas
- **Do not regenerate tiles after runs exist.** `evaluate` reads GT by `tile_id` from the current `metadata.csv`, so old predictions would be scored against new tiles without any error.
- Paths in the configs are relative to the repo root. Run everything from `medical/`.
- **SAM3:** `build_sam3_image_model(enable_inst_interactivity=True)`.
  - Images: `Sam3Processor.set_image` then `model.predict_inst`.
  - Video: the **same** model's tracker, `model.inst_interactive_predictor.model`, with `tracker.backbone = model.backbone`. Frames are fed from memory, resized to 1008 and normalized with mean=std=0.5.
- The decoder grid is 72×72 (1008/14); DINOv3 has 64×64.
- The DINOv3 feature cache is written atomically, because shards share reference tiles. A read must return float32: this was a bug and is now covered by a test.
- `third_party/insid3` is imported by putting its directory on `sys.path` (module names `models`, `utils`). Its `utils/data.py` needs `pycocotools`.

## Status (2026-12-17)
- **Done locally:**
  - BCSS fully downloaded and tiled; episodes generated;
  - all code written and reviewed against the originals;
  - all tests pass.
- **Not yet run with the real DINOv3 / SAM3 (no GPU locally).** First on the server:
  1. Smoke test: query = reference should give Dice close to 1. This also checks the SAM3 tracker for MedPro.
  2. PerSAM with the guidance modules on vs off must give different masks.
  3. Check that the INSID3 CRF package loads; otherwise it falls back to bilinear with a warning.
  4. Full run: 5 methods × 2 classes × 10 seeds.
- **Later (survey RQ1–3):** K=3/5, the 2/1/0.5 µm/px sweep, pathology encoders (UNI, Virchow2, …), TIGER, WSSS4LUAD.

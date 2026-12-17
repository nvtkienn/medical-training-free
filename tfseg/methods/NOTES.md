# Porting notes: every deviation from the original code

Shared setting for all methods:
- **Encoder:** DINOv3 ViT-L/16 at 1024 px (64×64 grid). Features are last-layer patch tokens after the final norm (`get_intermediate_layers(n=1, reshape=True, norm=True)`), L2-normalized. The register and CLS tokens are excluded.
- **Promptable segmenter:** SAM3. Images go through `predict_inst`; mask-memory propagation uses the SAM3 tracker. No text prompts.
- **Data:** BCSS tiles of 1024 px at 0.5 µm/px. Binary task per class.

| Method | Original | Change here | Why |
|---|---|---|---|
| **INSID3** | `third_party/insid3/models/insid3.py` | **None.** The original class runs unchanged, with the shared DINOv3 module. `mask_refiner=crf`; falls back to bilinear (with a warning) if the `CRF` package is missing. | The baseline is kept as in the paper. |
| **PerSAM** | `third_party/Personalize-SAM/persam.py` + `per_segment_anything/modeling/transformer.py` | **Full method kept.** Target-guided attention and target-semantic prompting are re-applied to the SAM3 decoder by `tfseg/backbones/persam_hooks.py`; tested numerically identical to the original patched decoder, including its in-place `queries += target_embedding` side effect. The target embedding is the masked mean of the SAM3 image embedding of the reference, like the original. Only change: the location prior and `attn_sim` come from DINOv3 similarity instead of SAM-feature similarity; `attn_sim` is resized to the SAM3 decoder grid (72×72 instead of 64×64). | Shared-encoder setting. |
| **GF-SAM** | `third_party/GF-SAM/matcher/GFSAM.py` | DINOv2 (518 px, 37×37, `x_prenorm`) is replaced by the shared DINOv3 feature (64×64). SAM-HQ `predict_torch` in batches of 64 is replaced by one SAM3 call per point. Max points 128 → **383**, to keep the original point density (128/37² ≈ 9.3% of cells) on the 64×64 grid; set 128 to reproduce the literal cap. | Shared backbone. Results do not depend on the batching. The point→mask graph, the weak components, the mask growth, the point consistency and the triplet selection are copied line by line. |
| **MedPro** | `third_party/MedPro/notebooks/infer_dino.py`, `dino_select.py` | SAM2-small video predictor → SAM3 tracker. DINOv2-base (HF) selector → shared DINOv3 feature. Histogram matching is per RGB channel (same `match_histograms(channel_axis=-1)` call). Zoom-in padding 50 px@256 → 200 px@1024. The "ratio" rule that picks one of 3 supports by slice position is dropped. | The original works on 3D CT/MRI volumes with 3 supports; here we have 2D patches with K=1. |

## Points to watch (not bugs, but they change behaviour on H&E)
- **MedPro zoom-in** assumes the target lies at the same position in reference and query, which holds for organs but not for tissue patches. In H&E the bbox of the reference mask often covers almost the whole tile, so zoom-in ≈ global view. Report this rather than "fix" it.
- **PerSAM** is designed for a single object, while tumor and stroma are many scattered regions. A single positive point plus a box is expected to under-segment. This is a property of the method.
- **GF-SAM** `find_points` uses `topk = min(int(sum(sim)), max_points)`. Points are grid-corner coordinates scaled to pixels with no half-patch offset, as in the original `apply_coords`.
- **SAM3 tracker from memory frames** (`SAM3.propagate`): frames are resized to 1008 and normalized with mean=std=0.5, as in `io_utils`. The tracker reuses the image model's backbone. **Smoke-test on the server first** (query = reference should give Dice ≈ 1).
- DINOv3 patch size is 16 (DINOv2: 14), so grid sizes differ from the papers.

## Smaller differences found in the review (kept on purpose, listed for transparency)
- **MedPro predictor.** The original uses FS-MedSAM2's `SAM2VideoPredictor`, which is vanilla SAM2 plus `init_state_by_np_data`, with these postprocessing overrides:
  - `binarize_mask_from_pts_for_mem_enc=true`;
  - `fill_hole_area=8`;
  - dynamic multimask.
  The SAM3 tracker here has dynamic multimask but `fill_hole_area=0`. This was left as is: it only fills holes of about 8 low-res pixels, and SAM3 applies it at full resolution through a CUDA extension. Frame normalization follows each model's own convention: ImageNet mean/std for SAM2, 0.5/0.5 for SAM3.
- **MedPro selector.** The original averages DINOv2 `last_hidden_state` tokens without L2 normalization, then normalizes the prototype. Here the tokens are L2-normalized first, as in the shared feature. The background prototype is "1 − mask" over the whole tile, including padding and ignore pixels, as in the original, which knows nothing about ignore labels.
- **GF-SAM point cap.** Now scaled to 383 (see table). With the literal 128, only about 3% of the 64×64 cells could become prompts, against 9.3% in the original. Scattered tissue would then be under-covered.
- **GF-SAM features.** The original uses `x_prenorm` (before the last LayerNorm); here the features are after the norm. Cosine similarity is computed either way.
- **PerSAM target embedding.** It averages the reference features at grid cells where the mask covers more than 0, the same as the original's `bilinear(mask) > 0`.

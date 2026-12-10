# Where Depth Fails

**A Cross-Material Benchmark for Multimodal Anomaly Detection on Cylindrical Food Packaging**

MSc Artificial Intelligence dissertation, University of Sheffield, 2026 — Tianruo Mao

This repository has the code for my MSc dissertation. The work asks a question that comes before choosing a detection model: **when does a time-of-flight (ToF) depth sensor give wrong data, and why?** It then measures how those failures affect unsupervised anomaly detection on real packaging.

## Highlights

- **Five-channel ToF dataset with the raw sensor signals kept.** Captured with an Azure Kinect DK: registered RGB, native (unregistered) RGB, depth, IR amplitude and per-pixel validity. Most public datasets drop IR and validity, but those are exactly the signals needed to study depth failure.
- **Depth failure does not rise steadily from opaque to transparent materials.** Invalid-depth rates are 4.8% for an empty PET bottle, 13.0% for a printed aluminium can and 24.4% for a water-filled PET bottle. The empty and filled bottles are the same physical bottles, so the only change is the fill. A Fresnel analysis attributes the jump to a roughly 7× drop in inner-wall reflectance (PET/air 4.9% → PET/water 0.69%).
- **Mask fragmentation metric.** The spatial spread of invalid pixels, not only how many there are, sets the noise floor after detrending. PET fragmentation is 3.6× that of the aluminium can.
- **Geometry and material play different roles.** Geometry fixes *where* the failure band falls: its peak column moves at most 2 pixels across 4 orientations. Material changes *how strong* it is: wrapping in matte paper cuts the invalid rate about 6×.
- **Benchmark finding.** On densely printed cans, RGB-only reconstruction ranks the wrong way, because dents expose smooth metal that is easier to reconstruct than the print. A discriminative method (PatchCore) does not have this problem.

## Method

- **Row-wise robust detrending.** A quadratic polynomial is fitted to each row, with two-pass MAD (median absolute deviation) outlier rejection, to remove cylinder curvature from the depth map.
- **Gated autoencoder.** RGB and depth pass through a shared frozen ResNet-18 (layers 2–3, 384 channels at 1/8 resolution). The depth branch is weighted by a fixed reliability prior **R**, built from validity and log-IR with no learnable parameters, multiplied by a learned gate **g**. Weighting by the fixed R keeps the gate from collapsing to "ignore depth".
- **Score fusion.** Normalised RGB and depth anomaly maps are fused. The image-level score is the spatial maximum.

## Results (aluminium can test set, I-AUROC, mean ± std over 3 seeds)

| Configuration | I-AUROC |
| --- | --- |
| Gated AE, RGB only | 0.431 ± 0.013 |
| Gated AE, RGB + depth (main result) | 0.581 ± 0.034 |
| Gated AE, validity-only gating (no IR) | 0.585 ± 0.038 |
| PatchCore, RGB only (10% coreset) | 0.703 ± 0.022 |

Depth representation ablation: on synthetic dents (6 px wide, 10 mm deep), quadratic row-wise detrending reaches a fidelity AUC of 0.888 on the can, against 0.642 for the next-best variant, and halves residual std (1.31 vs 2.54 mm).

IR continuous-confidence gating gives no measurable gain. The pixels it could help are too sparse (about 0.10 per 8×8 feature cell), so area pooling dilutes the signal away. This marks a practical limit for gating of this kind.

## Dataset

| Category | Material | Train (good) | Test |
| --- | --- | --- | --- |
| redbull | Printed aluminium can | 140 | 309 (144 good, 153 dent, 6 puncture, 6 scratch) |
| bottle_empty | Transparent PET | 140 | — |
| bottle_water | Transparent PET + water | 140 | — |

- 24 hand-made dents across 6 cans, in four nominal width tiers (5–8, 10–14, 16–20 and 22+ mm).
- Train and test are split by physical unit, never by frame, so a model cannot score well by recognising which can it is.
- A further 40 frames of tinplate cans (bare and paper-wrapped) are used only for the geometry-versus-material comparison.

The dataset is not included in this repository. It is available from the author on reasonable request.

## Usage

<!-- TODO: fill in from the actual code -->

```bash
# install
pip install -r requirements.txt

# train / evaluate — replace with the real entry points
python <train_script>.py --category redbull --seed 0
python <eval_script>.py  --category redbull
```

## Limitations

- Detection is evaluated on the aluminium can only.
- The water-filled bottles used carbonated water. Bubble scattering may add to the 24.4% invalid rate, and no still-water control was run.
- Row-wise fitting breaks down as a dent covers more of the row; the detectable range is roughly the 16–20 mm tier.
- The depth branch uses ImageNet normalisation, which does not match the statistics of depth residuals.
- There is no comparison on MVTec 3D-AD.

## Citation

```
Mao, T. (2026). Where Depth Fails: A Cross-Material Benchmark for Multimodal
Anomaly Detection on Cylindrical Food Packaging. MSc dissertation,
University of Sheffield.
```

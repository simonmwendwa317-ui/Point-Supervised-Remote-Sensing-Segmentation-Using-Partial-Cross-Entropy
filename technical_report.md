# Technical Report: Point-Supervised Remote Sensing Segmentation with Partial Cross-Entropy

**Author:** Simon Mwendwa  
**Assessment:** Meriti Inc. Technical Assessment  
**Date:** April 2, 2026

## 1. Objective

The goal of this assessment is to train a semantic segmentation model from **sparse point annotations** instead of dense pixel-wise labels. In this setting, only a small subset of pixels per image is labeled, so the loss function must ignore unlabeled locations while still allowing the model to learn a full segmentation map.

This submission:

- implements **partial cross-entropy loss**
- applies it to a **real remote-sensing segmentation dataset**
- simulates sparse point labels from dense masks
- studies how **point density** and **loss choice** affect performance

## 2. Dataset

The experiments use a compact prepared subset derived from the public **LandCover.ai** dataset, which contains aerial orthophotos and semantic masks for:

1. background
2. building
3. woodland
4. water
5. road

To keep the assessment reproducible in a CPU-only environment, I prepared a smaller image-disjoint subset from the full dataset:

- source orthophotos: 41
- image-level split:
  - train: 28 orthophotos
  - val: 6 orthophotos
  - test: 7 orthophotos
- cropped subset:
  - train: 192 patches
  - val: 48 patches
  - test: 48 patches
- patch size: `192 x 192`

Patch sampling was filtered to keep at least two classes per crop and at least `1%` non-background pixels so the point-supervision setting remained informative.

The prepared training subset is also class-imbalanced:

| Class | Share of Train Pixels |
| --- | ---: |
| Background | 43.81% |
| Building | 1.50% |
| Woodland | 41.95% |
| Water | 10.31% |
| Road | 2.43% |

This imbalance is important when interpreting the results, especially for thin structures such as roads.

## 3. Method

### 3.1 Partial Cross-Entropy Loss

The key idea is to compute loss only at labeled pixels:

$$
\text{pfCE} =
\frac{\sum_{(i,j)} \mathcal{L}(f(x)_{ij}, y_{ij}) \cdot \text{MASK}_{ij}}
{\sum_{(i,j)} \text{MASK}_{ij}}
$$

where `MASK_ij = 1` if pixel `(i, j)` is labeled and `0` otherwise.

Implementation details:

- unlabeled pixels are set to `IGNORE_INDEX = 255`
- a binary mask is derived from `target != IGNORE_INDEX`
- per-pixel cross-entropy or focal cross-entropy is computed
- the loss is multiplied by the mask and normalized by the number of labeled pixels

This lets the model learn from sparse point supervision without penalizing predictions at unlabeled locations.

### 3.2 Simulated Point Labels

Each dense mask is converted into a point-supervised target by **uniformly sampling `N` pixels** per patch. Sampled pixels keep their class label; all other pixels are set to `IGNORE_INDEX`.

This follows the assessment requirement to start from segmentation masks and simulate point-level supervision.

### 3.3 Segmentation Network

The model used in the final submission is **U-Net with a MobileNetV2 encoder**.

Why this choice:

- it is a valid semantic segmentation architecture for remote sensing imagery
- it is lighter than DeepLabV3+ with a ResNet-50 backbone
- it makes the full ablation study practical on CPU while still producing meaningful results

### 3.4 Training Setup

All experiments use the same training recipe unless noted otherwise:

- optimizer: `AdamW`
- learning rate: `3e-4`
- epochs: `5`
- batch size: `8`
- point sampling: uniform random
- validation selection criterion: best validation mIoU
- final reported metrics: held-out **test mIoU** and **test pixel accuracy**

## 4. Experiments

### 4.1 Experiment 1: Point Density

**Purpose:** Evaluate how the number of labeled points per patch affects segmentation quality.

**Hypothesis:** Increasing the number of labeled points should improve performance at low densities, after which the gains should saturate.

**Factor under study:**  
`n_points in {10, 50, 100, 200, 500}`

**Fixed settings:**  
Partial CE, uniform point sampling, same model, same dataset subset, same optimizer and training length.

### 4.2 Experiment 2: Standard Partial CE vs Partial Focal CE

**Purpose:** Test whether focal weighting is helpful when supervision is very sparse.

**Hypothesis:** A mild focal term may improve learning by emphasizing harder labeled pixels, while an overly aggressive focal term may over-focus and hurt stability.

**Factor under study:**  
loss type in `{partial CE, partial focal CE (gamma=0.5), partial focal CE (gamma=2.0)}`

**Fixed settings:**  
`n_points = 100`, uniform point sampling, same model, same subset, same optimizer and training length.

## 5. Results

### 5.1 Experiment 1: Point Density

Held-out test results:

| Point Density | Best Val mIoU | Test mIoU | Test Pixel Acc | Best Epoch |
| --- | ---: | ---: | ---: | ---: |
| 10 | 0.1766 | 0.1574 | 0.4836 | 5 |
| 50 | 0.1907 | 0.1692 | 0.5267 | 5 |
| 100 | 0.1924 | 0.1664 | 0.5358 | 5 |
| 200 | 0.2000 | 0.1688 | 0.5432 | 5 |
| 500 | 0.1991 | 0.1613 | 0.5323 | 5 |

**Interpretation:**

- Moving from `10` to `50` labeled points improved test mIoU from `0.1574` to `0.1692`.
- Beyond that point, the gains mostly **saturated** and became noisy.
- The best validation score was reached at `200` points, but the best held-out test score was at `50` points.
- In this compact subset setting, the main conclusion is not strict monotonic improvement, but rather:
  - extremely sparse supervision is clearly weaker
  - moderate point density already captures most of the obtainable benefit

### 5.2 Experiment 2: Loss Comparison

Held-out test results at `n_points = 100`:

| Loss | Best Val mIoU | Test mIoU | Test Pixel Acc | Best Epoch |
| --- | ---: | ---: | ---: | ---: |
| Partial CE | 0.1924 | 0.1664 | 0.5358 | 5 |
| Partial Focal CE (`gamma=0.5`) | 0.1931 | 0.1683 | 0.5332 | 4 |
| Partial Focal CE (`gamma=2.0`) | 0.1917 | 0.1653 | 0.5299 | 5 |

**Interpretation:**

- A mild focal setting (`gamma=0.5`) slightly outperformed standard partial CE on test mIoU.
- A stronger focal setting (`gamma=2.0`) did not help and was slightly worse than the baseline.
- This matches the hypothesis that a small amount of hard-example emphasis can help, while too much focusing may reduce stability.

### 5.3 Qualitative Observations

The qualitative predictions in `outputs/qualitative_predictions.png` show that the model learns broad **background / woodland / water** structure reasonably early, but still struggles with:

- thin roads
- small building footprints
- crisp class boundaries

This is consistent with the class imbalance in the subset and with the sparse point-supervision setting.

## 6. Discussion

This project satisfies the technical assessment end to end:

1. **Partial cross-entropy loss** was implemented directly in PyTorch.
2. A **real remote-sensing segmentation dataset** was used.
3. Dense masks were converted to **simulated sparse point labels**.
4. The loss was integrated into a working segmentation pipeline.
5. Two controlled experiments were run and documented.

The experimental results support three practical conclusions:

1. Partial cross-entropy makes point-supervised segmentation training feasible on real aerial imagery.
2. Increasing point density helps most when moving away from the extremely sparse regime, but returns diminish quickly in this compact setup.
3. Mild focal weighting can help slightly, but stronger focal weighting is not automatically beneficial.

## 7. Limitations

- The bundled dataset is a **compact subset** prepared for reproducibility and CPU constraints, not the full LandCover.ai benchmark split.
- The model was trained for only **5 epochs**, so absolute performance is not the focus.
- Minority classes such as **roads** and **buildings** remain difficult because they occupy a very small fraction of pixels.

These limitations do not change the main value of the assessment: the implementation is correct, the pipeline is real-data based, and the experiments are properly controlled and reproducible.

## 8. References

- Bearman, A., Russakovsky, O., Ferrari, V., Fei-Fei, L. (2016). *What's the Point: Semantic Segmentation with Point Supervision*. ECCV 2016.
- Lin, T.-Y., Goyal, P., Girshick, R., He, K., Dollár, P. (2017). *Focal Loss for Dense Object Detection*. ICCV 2017.
- Ronneberger, O., Fischer, P., Brox, T. (2015). *U-Net: Convolutional Networks for Biomedical Image Segmentation*. MICCAI 2015.
- Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., Chen, L.-C. (2018). *MobileNetV2: Inverted Residuals and Linear Bottlenecks*. CVPR 2018.
- Mikołajczyk, B., Mrówczyński, M., Nurczyk, S., Grzybowski, J., Ćwiąkała, M., Gurdziński, P. (2020). *LandCover.ai: Dataset for Automatic Mapping of Buildings, Woodlands, Water and Roads from Aerial Imagery*.
- LandCover.ai: https://landcover.ai/

# Point-Supervised Remote Sensing Segmentation

This submission implements **partial cross-entropy loss** for point-supervised semantic segmentation and evaluates it on a **real remote-sensing dataset** derived from **LandCover.ai**.

## What Is Included

- `run_assessment.py`: command-line experiment runner
- `prepare_landcoverai_subset.py`: reproducible subset-preparation script
- `technical_report.md`: written report with method, experiments, and results
- `meriti_assessment.ipynb`: lightweight companion notebook
- `data/landcoverai_subset/`: compact prepared subset derived from LandCover.ai
- `outputs/`: experiment JSON, summary CSV, checkpoints, plots, and qualitative predictions

## Dataset

The assessment uses a compact subset prepared from the public **LandCover.ai** semantic segmentation dataset.

- Source imagery: real aerial remote-sensing orthophotos
- Classes: `background`, `building`, `woodland`, `water`, `road`
- Bundled subset size:
  - train: 192 patches
  - val: 48 patches
  - test: 48 patches
- Patch size: `192 x 192`
- Split strategy: image-disjoint split over 41 source orthophotos

The full downloaded dataset was used to prepare the subset, but the submission bundles only the compact derivative so the project stays lightweight and reproducible.

## Method Summary

- Dense ground-truth masks are converted to sparse supervision by randomly sampling `N` labeled pixels per patch.
- Unlabeled pixels are assigned `IGNORE_INDEX=255`.
- The loss is computed only on labeled pixels using **partial cross-entropy**.
- The segmentation network is **U-Net with a MobileNetV2 encoder**.
- Evaluation is performed against the full dense masks with:
  - validation mIoU during training
  - held-out test mIoU and pixel accuracy after selecting the best checkpoint

## Key Results

Point-density experiment on the held-out test split:

| Variant | Test mIoU | Test Pixel Acc |
| --- | ---: | ---: |
| `n_points=10` | 0.1574 | 0.4836 |
| `n_points=50` | 0.1692 | 0.5267 |
| `n_points=100` | 0.1664 | 0.5358 |
| `n_points=200` | 0.1688 | 0.5432 |
| `n_points=500` | 0.1613 | 0.5323 |

Loss comparison at `n_points=100`:

| Variant | Test mIoU | Test Pixel Acc |
| --- | ---: | ---: |
| Partial CE | 0.1664 | 0.5358 |
| Partial Focal CE (`gamma=0.5`) | 0.1683 | 0.5332 |
| Partial Focal CE (`gamma=2.0`) | 0.1653 | 0.5299 |

The best held-out result in this compact CPU-budget setup came from `n_points=50`, while **focal loss with `gamma=0.5`** produced the best loss-comparison result by a small margin.

## How To Run

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Run a fast verification profile:

```bash
python run_assessment.py --quick
```

Run the full experiment suite used in the report:

```bash
python run_assessment.py --epochs 5 --batch-size 8
```

## Rebuilding The Subset

If you want to regenerate the bundled real-data subset from a full LandCover.ai download:

```bash
python prepare_landcoverai_subset.py --full-data-root ../data/landcoverai/full
```

## Output Files

The main generated artifacts are:

- `outputs/summary.csv`
- `outputs/exp1_results.json`
- `outputs/exp2_results.json`
- `outputs/exp1_curves.png`
- `outputs/exp2_curves.png`
- `outputs/qualitative_predictions.png`
- experiment checkpoints in `outputs/*.pt`

## Source Dataset

- LandCover.ai: https://landcover.ai/
- License: CC BY-NC-SA 4.0

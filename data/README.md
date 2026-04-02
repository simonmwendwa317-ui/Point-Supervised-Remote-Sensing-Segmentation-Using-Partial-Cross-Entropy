# Data Notes

This submission uses a compact prepared subset derived from the public **LandCover.ai** remote-sensing semantic segmentation dataset.

Contents:
- `landcoverai_subset/manifest.csv`: split manifest used by `run_assessment.py`
- `landcoverai_subset/images/<split>/`: RGB patch crops
- `landcoverai_subset/masks/<split>/`: dense segmentation masks
- `landcoverai_subset/metadata.json`: subset-generation metadata

The subset is generated from the full dataset with:

```bash
python prepare_landcoverai_subset.py --full-data-root ../data/landcoverai/full
```

Rationale:
- The full public archive is large, so the submission bundles a smaller real-data subset for reproducibility.
- The assessment experiments still use genuine remote-sensing imagery and dense masks from a public benchmark.

Source dataset:
- LandCover.ai: https://landcover.ai/
- License: CC BY-NC-SA 4.0

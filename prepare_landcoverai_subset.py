import argparse
import csv
import json
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
from PIL import Image


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
DEFAULT_FULL_DATA_ROOT = REPO_ROOT / "data" / "landcoverai"
DEFAULT_OUTPUT_ROOT = SCRIPT_DIR / "data" / "landcoverai_subset"
SEED = 42
SUPPORTED_SUFFIXES = {".tif", ".tiff", ".png", ".jpg", ".jpeg"}


def resolve_path(value: str, base_dir: Path) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return (base_dir / path).resolve()


def discover_data_dirs(full_root: Path) -> Tuple[Path, Path]:
    images_dir = full_root / "images"
    masks_dir = full_root / "masks"
    if images_dir.exists() and masks_dir.exists():
        return images_dir, masks_dir

    candidate_images = [path for path in full_root.rglob("images") if path.is_dir()]
    candidate_masks = [path for path in full_root.rglob("masks") if path.is_dir()]
    if candidate_images and candidate_masks:
        return candidate_images[0], candidate_masks[0]

    raise FileNotFoundError(
        "Could not locate 'images' and 'masks' directories under "
        f"{full_root}"
    )


def list_files(directory: Path) -> Dict[str, Path]:
    paths = {}
    for path in directory.rglob("*"):
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES:
            paths[path.stem] = path
    if not paths:
        raise FileNotFoundError(f"No supported files found under {directory}")
    return paths


def train_val_test_split(stems: List[str]) -> Dict[str, List[str]]:
    rng = np.random.default_rng(SEED)
    ordered = list(stems)
    rng.shuffle(ordered)

    total = len(ordered)
    train_end = max(1, int(total * 0.7))
    val_end = max(train_end + 1, int(total * 0.85))
    return {
        "train": ordered[:train_end],
        "val": ordered[train_end:val_end],
        "test": ordered[val_end:],
    }


def build_value_mapping(mask_paths: Iterable[Path]) -> Dict[int, int]:
    values = set()
    for path in mask_paths:
        mask = np.array(Image.open(path).convert("L"), dtype=np.uint8)
        values.update(int(value) for value in np.unique(mask))

    ordered = sorted(values)
    return {value: idx for idx, value in enumerate(ordered)}


def remap_mask(mask_np: np.ndarray, value_mapping: Dict[int, int]) -> np.ndarray:
    remapped = np.zeros_like(mask_np, dtype=np.uint8)
    for raw_value, mapped_value in value_mapping.items():
        remapped[mask_np == raw_value] = mapped_value
    return remapped


def accept_patch(mask_np: np.ndarray, min_classes: int, min_foreground_ratio: float) -> bool:
    unique_values = np.unique(mask_np)
    foreground_ratio = float((mask_np != 0).mean())
    return len(unique_values) >= min_classes and foreground_ratio >= min_foreground_ratio


def save_patch(
    image_patch: Image.Image,
    mask_patch: np.ndarray,
    output_root: Path,
    split: str,
    stem: str,
    patch_idx: int,
) -> Tuple[str, str]:
    image_rel = Path("images") / split / f"{stem}_{patch_idx:04d}.png"
    mask_rel = Path("masks") / split / f"{stem}_{patch_idx:04d}.png"
    image_path = output_root / image_rel
    mask_path = output_root / mask_rel
    image_path.parent.mkdir(parents=True, exist_ok=True)
    mask_path.parent.mkdir(parents=True, exist_ok=True)

    image_patch.save(image_path)
    Image.fromarray(mask_patch).save(mask_path)
    return str(image_rel), str(mask_rel)


def build_subset(
    full_root: Path,
    output_root: Path,
    patch_size: int,
    train_patches: int,
    val_patches: int,
    test_patches: int,
    min_classes: int,
    min_foreground_ratio: float,
) -> None:
    images_dir, masks_dir = discover_data_dirs(full_root)
    image_paths = list_files(images_dir)
    mask_paths = list_files(masks_dir)
    common_stems = sorted(set(image_paths) & set(mask_paths))
    if not common_stems:
        raise RuntimeError("No matching image/mask file pairs were found.")

    split_map = train_val_test_split(common_stems)
    split_targets = {
        "train": train_patches,
        "val": val_patches,
        "test": test_patches,
    }

    value_mapping = build_value_mapping(mask_paths[stem] for stem in common_stems)
    if len(value_mapping) < 2:
        raise RuntimeError(
            f"Mask inspection produced too few label values: {value_mapping}"
        )

    output_root.mkdir(parents=True, exist_ok=True)
    manifest_rows: List[Dict[str, str]] = []
    rng = np.random.default_rng(SEED)

    for split, stems in split_map.items():
        if not stems:
            raise RuntimeError(f"Split {split!r} ended up empty.")
        target_count = split_targets[split]
        generated = 0
        attempts = 0
        max_attempts = target_count * 200

        while generated < target_count and attempts < max_attempts:
            attempts += 1
            stem = str(rng.choice(stems))
            image_path = image_paths[stem]
            mask_path = mask_paths[stem]

            image = Image.open(image_path).convert("RGB")
            mask = Image.open(mask_path).convert("L")
            width, height = image.size
            if width < patch_size or height < patch_size:
                continue

            x0 = int(rng.integers(0, width - patch_size + 1))
            y0 = int(rng.integers(0, height - patch_size + 1))
            crop_box = (x0, y0, x0 + patch_size, y0 + patch_size)

            image_patch = image.crop(crop_box)
            raw_mask_patch = np.array(mask.crop(crop_box), dtype=np.uint8)
            mask_patch = remap_mask(raw_mask_patch, value_mapping)
            if not accept_patch(mask_patch, min_classes, min_foreground_ratio):
                continue

            image_rel, mask_rel = save_patch(
                image_patch=image_patch,
                mask_patch=mask_patch,
                output_root=output_root,
                split=split,
                stem=stem,
                patch_idx=generated,
            )
            manifest_rows.append(
                {
                    "split": split,
                    "image": image_rel,
                    "mask": mask_rel,
                    "source_stem": stem,
                    "x0": str(x0),
                    "y0": str(y0),
                    "patch_size": str(patch_size),
                }
            )
            generated += 1

        if generated != target_count:
            raise RuntimeError(
                f"Only generated {generated}/{target_count} patches for split={split}. "
                "Consider lowering the acceptance threshold."
            )

    manifest_path = output_root / "manifest.csv"
    with manifest_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["split", "image", "mask", "source_stem", "x0", "y0", "patch_size"],
        )
        writer.writeheader()
        writer.writerows(manifest_rows)

    metadata = {
        "full_data_root": str(full_root),
        "images_dir": str(images_dir),
        "masks_dir": str(masks_dir),
        "patch_size": patch_size,
        "split_targets": split_targets,
        "source_image_count": len(common_stems),
        "image_level_split_counts": {split: len(stems) for split, stems in split_map.items()},
        "label_value_mapping": {str(key): value for key, value in value_mapping.items()},
        "seed": SEED,
        "min_classes": min_classes,
        "min_foreground_ratio": min_foreground_ratio,
    }
    (output_root / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    print(json.dumps(metadata, indent=2))
    print(f"Prepared subset saved to: {output_root}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create a compact LandCover.ai patch subset for the assessment."
    )
    parser.add_argument(
        "--full-data-root",
        default=str(DEFAULT_FULL_DATA_ROOT),
        help="Directory containing the full downloaded LandCover.ai dataset.",
    )
    parser.add_argument(
        "--output-root",
        default=str(DEFAULT_OUTPUT_ROOT),
        help="Where the prepared patch subset should be written.",
    )
    parser.add_argument("--patch-size", type=int, default=192)
    parser.add_argument("--train-patches", type=int, default=192)
    parser.add_argument("--val-patches", type=int, default=48)
    parser.add_argument("--test-patches", type=int, default=48)
    parser.add_argument("--min-classes", type=int, default=2)
    parser.add_argument("--min-foreground-ratio", type=float, default=0.01)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    full_root = resolve_path(args.full_data_root, REPO_ROOT)
    output_root = resolve_path(args.output_root, REPO_ROOT)
    build_subset(
        full_root=full_root,
        output_root=output_root,
        patch_size=args.patch_size,
        train_patches=args.train_patches,
        val_patches=args.val_patches,
        test_patches=args.test_patches,
        min_classes=args.min_classes,
        min_foreground_ratio=args.min_foreground_ratio,
    )


if __name__ == "__main__":
    main()

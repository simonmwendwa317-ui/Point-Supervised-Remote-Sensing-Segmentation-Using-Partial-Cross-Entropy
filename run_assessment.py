import argparse
import csv
import json
import os
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
os.environ.setdefault("MPLCONFIGDIR", str(REPO_ROOT / ".mplconfig"))
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

try:
    import matplotlib.pyplot as plt
except ImportError:  # pragma: no cover
    plt = None

import segmentation_models_pytorch as smp


SEED = 42
IGNORE_INDEX = 255
NUM_CLASSES = 5
LANDCOVER_CLASSES = ["Background", "Building", "Woodland", "Water", "Road"]
LANDCOVER_COLORS = [
    (230, 230, 230),
    (80, 80, 80),
    (34, 139, 34),
    (65, 105, 225),
    (220, 20, 60),
]
DEFAULT_DATASET_ROOT = SCRIPT_DIR / "data" / "landcoverai_subset"
DEFAULT_OUTPUT_DIR = SCRIPT_DIR / "outputs"


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_path(value: str, base_dir: Path) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return (base_dir / path).resolve()


def load_manifest(dataset_root: Path) -> List[Dict[str, str]]:
    manifest_path = dataset_root / "manifest.csv"
    if not manifest_path.exists():
        raise FileNotFoundError(
            "Prepared dataset manifest not found. "
            f"Expected: {manifest_path}"
        )

    with manifest_path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


class PartialCrossEntropyLoss(nn.Module):
    def __init__(
        self,
        ignore_index: int = IGNORE_INDEX,
        use_focal: bool = False,
        gamma: float = 2.0,
        weight: Optional[torch.Tensor] = None,
        eps: float = 1e-8,
    ):
        super().__init__()
        self.ignore_index = ignore_index
        self.use_focal = use_focal
        self.gamma = gamma
        self.weight = weight
        self.eps = eps

    def _ce_loss_per_pixel(
        self, log_p: torch.Tensor, target: torch.Tensor
    ) -> torch.Tensor:
        log_pt = log_p.gather(1, target.unsqueeze(1).clamp_min(0)).squeeze(1)
        per_pixel_ce = -log_pt

        if self.weight is not None:
            class_w = self.weight.to(log_p.device)[target.clamp_min(0)]
            per_pixel_ce = per_pixel_ce * class_w

        return per_pixel_ce

    def _focal_loss_per_pixel(
        self, log_p: torch.Tensor, target: torch.Tensor
    ) -> torch.Tensor:
        log_pt = log_p.gather(1, target.unsqueeze(1).clamp_min(0)).squeeze(1)
        pt = log_pt.exp()
        focal_weight = (1.0 - pt) ** self.gamma
        per_pixel_ce = -log_pt

        if self.weight is not None:
            class_w = self.weight.to(log_p.device)[target.clamp_min(0)]
            per_pixel_ce = per_pixel_ce * class_w

        return focal_weight * per_pixel_ce

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if mask is None:
            mask = (target != self.ignore_index).float()
        else:
            mask = mask.float()

        total_labeled = mask.sum()
        if total_labeled < self.eps:
            return pred.sum() * 0.0

        target_safe = target.clone()
        target_safe[target == self.ignore_index] = 0
        log_p = F.log_softmax(pred, dim=1)

        if self.use_focal:
            per_pixel_loss = self._focal_loss_per_pixel(log_p, target_safe)
        else:
            per_pixel_loss = self._ce_loss_per_pixel(log_p, target_safe)

        return (per_pixel_loss * mask).sum() / (total_labeled + self.eps)


def simulate_point_labels(
    label: np.ndarray,
    n_points: int,
    ignore_index: int = IGNORE_INDEX,
    strategy: str = "uniform",
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    if rng is None:
        rng = np.random.default_rng()

    height, width = label.shape
    point_label = np.full((height, width), ignore_index, dtype=np.uint8)

    if strategy == "uniform":
        flat_indices = rng.choice(
            height * width, size=min(n_points, height * width), replace=False
        )
        rows, cols = np.unravel_index(flat_indices, (height, width))
        point_label[rows, cols] = label[rows, cols]
        return point_label

    if strategy == "per_class":
        points_per_class = max(1, n_points // NUM_CLASSES)
        for cls_idx in range(NUM_CLASSES):
            ys, xs = np.where(label == cls_idx)
            if len(ys) == 0:
                continue
            chosen = rng.choice(
                len(ys), size=min(points_per_class, len(ys)), replace=False
            )
            point_label[ys[chosen], xs[chosen]] = cls_idx
        return point_label

    raise ValueError(f"Unknown point strategy: {strategy}")


class PreparedLandCoverDataset(Dataset):
    def __init__(
        self,
        dataset_root: Path,
        split: str,
        n_points: int,
        point_strategy: str,
        augment: bool,
        image_size: Optional[int] = None,
    ):
        all_rows = load_manifest(dataset_root)
        self.rows = [row for row in all_rows if row["split"] == split]
        if not self.rows:
            raise ValueError(f"No rows found for split={split!r} under {dataset_root}")

        self.dataset_root = dataset_root
        self.split = split
        self.n_points = n_points
        self.point_strategy = point_strategy
        self.augment = augment and split == "train"
        self.image_size = image_size
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        self.split_offset = {"train": 11, "val": 29, "test": 47}[split]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        row = self.rows[idx]
        image = Image.open(self.dataset_root / row["image"]).convert("RGB")
        mask = Image.open(self.dataset_root / row["mask"]).convert("L")

        if self.image_size is not None:
            image = image.resize((self.image_size, self.image_size), Image.Resampling.BILINEAR)
            mask = mask.resize((self.image_size, self.image_size), Image.Resampling.NEAREST)

        image_np = np.array(image, dtype=np.uint8)
        full_label = np.array(mask, dtype=np.uint8)

        point_rng = np.random.default_rng(
            SEED * 1000 + self.split_offset * 100 + idx + self.n_points * 7
        )
        point_label = simulate_point_labels(
            full_label,
            self.n_points,
            strategy=self.point_strategy,
            rng=point_rng,
        )

        if self.augment:
            if random.random() > 0.5:
                image_np = np.fliplr(image_np).copy()
                full_label = np.fliplr(full_label).copy()
                point_label = np.fliplr(point_label).copy()
            if random.random() > 0.5:
                image_np = np.flipud(image_np).copy()
                full_label = np.flipud(full_label).copy()
                point_label = np.flipud(point_label).copy()

        image_float = image_np.astype(np.float32) / 255.0
        image_float = (image_float - self.mean) / self.std
        image_tensor = torch.from_numpy(image_float.transpose(2, 0, 1))

        return {
            "image": image_tensor,
            "full_label": torch.from_numpy(full_label).long(),
            "point_label": torch.from_numpy(point_label).long(),
            "image_path": row["image"],
        }


def build_model(num_classes: int, pretrained: bool) -> nn.Module:
    encoder_weights = "imagenet" if pretrained else None
    try:
        return smp.Unet(
            encoder_name="mobilenet_v2",
            encoder_weights=encoder_weights,
            in_channels=3,
            classes=num_classes,
            decoder_channels=(128, 64, 32, 16, 8),
        )
    except Exception as exc:
        if pretrained:
            print(
                "Pretrained encoder weights were not available in the current "
                f"environment. Continuing without pretrained weights. Details: {exc}"
            )
            return build_model(num_classes=num_classes, pretrained=False)
        raise


def compute_iou_miou(
    preds: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int = NUM_CLASSES,
    ignore_index: int = IGNORE_INDEX,
) -> Tuple[np.ndarray, float]:
    preds_np = preds.cpu().numpy().flatten()
    targets_np = targets.cpu().numpy().flatten()
    valid = targets_np != ignore_index
    preds_np = preds_np[valid]
    targets_np = targets_np[valid]

    iou_list = []
    for cls_idx in range(num_classes):
        tp = ((preds_np == cls_idx) & (targets_np == cls_idx)).sum()
        fp = ((preds_np == cls_idx) & (targets_np != cls_idx)).sum()
        fn = ((preds_np != cls_idx) & (targets_np == cls_idx)).sum()
        denom = tp + fp + fn
        iou_list.append(tp / denom if denom > 0 else float("nan"))

    iou_arr = np.array(iou_list, dtype=np.float64)
    return iou_arr, float(np.nanmean(iou_arr))


def compute_pixel_accuracy(
    preds: torch.Tensor, targets: torch.Tensor, ignore_index: int = IGNORE_INDEX
) -> float:
    valid = targets != ignore_index
    correct = (preds[valid] == targets[valid]).sum().item()
    total = valid.sum().item()
    return correct / total if total > 0 else 0.0


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: nn.Module,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0

    for batch in tqdm(loader, desc="  train", leave=False):
        images = batch["image"].to(device)
        point_label = batch["point_label"].to(device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = loss_fn(logits, point_label)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    return total_loss / max(len(loader), 1)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    loss_fn: nn.Module,
    device: torch.device,
) -> Dict[str, object]:
    model.eval()
    total_loss = 0.0
    all_preds: List[torch.Tensor] = []
    all_labels: List[torch.Tensor] = []

    for batch in tqdm(loader, desc="  eval", leave=False):
        images = batch["image"].to(device)
        point_label = batch["point_label"].to(device)
        full_label = batch["full_label"].to(device)

        logits = model(images)
        loss = loss_fn(logits, point_label)
        preds = logits.argmax(dim=1)
        total_loss += loss.item()
        all_preds.append(preds.cpu())
        all_labels.append(full_label.cpu())

    flat_preds = torch.cat([pred.flatten() for pred in all_preds])
    flat_labels = torch.cat([label.flatten() for label in all_labels])
    class_iou, miou = compute_iou_miou(flat_preds, flat_labels)
    pixel_acc = compute_pixel_accuracy(flat_preds, flat_labels)
    return {
        "loss": total_loss / max(len(loader), 1),
        "miou": miou,
        "pixel_acc": pixel_acc,
        "class_iou": class_iou.tolist(),
    }


def build_loaders(
    dataset_root: Path,
    config: Dict[str, object],
    batch_size: int,
    image_size: Optional[int],
) -> Tuple[PreparedLandCoverDataset, PreparedLandCoverDataset, PreparedLandCoverDataset, DataLoader, DataLoader, DataLoader]:
    train_ds = PreparedLandCoverDataset(
        dataset_root=dataset_root,
        split="train",
        n_points=int(config["n_points"]),
        point_strategy=str(config.get("point_strategy", "uniform")),
        augment=True,
        image_size=image_size,
    )
    val_ds = PreparedLandCoverDataset(
        dataset_root=dataset_root,
        split="val",
        n_points=int(config["n_points"]),
        point_strategy=str(config.get("point_strategy", "uniform")),
        augment=False,
        image_size=image_size,
    )
    test_ds = PreparedLandCoverDataset(
        dataset_root=dataset_root,
        split="test",
        n_points=int(config["n_points"]),
        point_strategy=str(config.get("point_strategy", "uniform")),
        augment=False,
        image_size=image_size,
    )

    pin_memory = torch.cuda.is_available()
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=pin_memory,
    )
    return train_ds, val_ds, test_ds, train_loader, val_loader, test_loader


def evaluate_checkpoint(
    checkpoint_path: Path,
    test_loader: DataLoader,
    device: torch.device,
    config: Dict[str, object],
) -> Dict[str, object]:
    model = build_model(num_classes=NUM_CLASSES, pretrained=False).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    loss_fn = PartialCrossEntropyLoss(
        ignore_index=IGNORE_INDEX,
        use_focal=bool(config.get("use_focal", False)),
        gamma=float(config.get("gamma", 2.0)),
    )
    return evaluate(model, test_loader, loss_fn, device)


def run_experiment(
    dataset_root: Path,
    config: Dict[str, object],
    output_dir: Path,
    device: torch.device,
    n_epochs: int,
    batch_size: int,
    image_size: Optional[int],
) -> Dict[str, object]:
    seed_everything(SEED)
    print("\n" + "=" * 72)
    print(f"Experiment: {config['exp_name']}")
    print(json.dumps(config, indent=2))
    print("=" * 72)

    (
        train_ds,
        val_ds,
        _test_ds,
        train_loader,
        val_loader,
        test_loader,
    ) = build_loaders(
        dataset_root=dataset_root,
        config=config,
        batch_size=batch_size,
        image_size=image_size,
    )

    model = build_model(num_classes=NUM_CLASSES, pretrained=bool(config.get("pretrained", False)))
    model = model.to(device)
    loss_fn = PartialCrossEntropyLoss(
        ignore_index=IGNORE_INDEX,
        use_focal=bool(config.get("use_focal", False)),
        gamma=float(config.get("gamma", 2.0)),
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config.get("lr", 3e-4)),
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs)

    history = {"train_loss": [], "val_loss": [], "val_miou": [], "val_pixel_acc": []}
    checkpoint_path = output_dir / f"{config['exp_name']}_best.pt"
    best_val_miou = float("-inf")
    best_epoch = 0

    for epoch in range(1, n_epochs + 1):
        start = time.time()
        train_loss = train_one_epoch(model, train_loader, optimizer, loss_fn, device)
        val_metrics = evaluate(model, val_loader, loss_fn, device)
        scheduler.step()

        history["train_loss"].append(train_loss)
        history["val_loss"].append(float(val_metrics["loss"]))
        history["val_miou"].append(float(val_metrics["miou"]))
        history["val_pixel_acc"].append(float(val_metrics["pixel_acc"]))

        if float(val_metrics["miou"]) > best_val_miou:
            best_val_miou = float(val_metrics["miou"])
            best_epoch = epoch
            torch.save(
                {
                    "config": config,
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "best_val_miou": best_val_miou,
                },
                checkpoint_path,
            )

        elapsed = time.time() - start
        print(
            f"Epoch {epoch:02d}/{n_epochs} | "
            f"train_loss={train_loss:.4f} | "
            f"val_loss={float(val_metrics['loss']):.4f} | "
            f"val_miou={float(val_metrics['miou']):.4f} | "
            f"val_pixel_acc={float(val_metrics['pixel_acc']):.4f} | "
            f"{elapsed:.1f}s"
        )

    test_metrics = evaluate_checkpoint(
        checkpoint_path=checkpoint_path,
        test_loader=test_loader,
        device=device,
        config=config,
    )

    result = {
        "config": config,
        "dataset": {
            "root": str(dataset_root),
            "train_samples": len(train_ds),
            "val_samples": len(val_ds),
            "test_samples": len(test_loader.dataset),
        },
        "history": history,
        "best_val_miou": best_val_miou,
        "best_epoch": best_epoch,
        "test_metrics": {
            "loss": float(test_metrics["loss"]),
            "miou": float(test_metrics["miou"]),
            "pixel_acc": float(test_metrics["pixel_acc"]),
            "class_iou": [float(x) for x in test_metrics["class_iou"]],
        },
        "checkpoint": str(checkpoint_path),
    }
    print(
        f"Best validation mIoU: {best_val_miou:.4f} at epoch {best_epoch} | "
        f"test mIoU={float(test_metrics['miou']):.4f}"
    )
    return result


def save_results(results: List[Dict[str, object]], path: Path) -> None:
    path.write_text(json.dumps(results, indent=2), encoding="utf-8")


def save_summary_csv(rows: Sequence[Dict[str, object]], path: Path) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def maybe_plot_histories(
    output_dir: Path,
    exp1_results: List[Dict[str, object]],
    exp2_results: List[Dict[str, object]],
) -> None:
    if plt is None:
        print("Skipping plots because matplotlib is not installed.")
        return

    def plot_result_group(
        results: List[Dict[str, object]],
        title_prefix: str,
        out_name: str,
        labels: List[str],
    ) -> None:
        if not results:
            return
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        colors = plt.cm.viridis(np.linspace(0.15, 0.85, len(results)))

        for idx, result in enumerate(results):
            axes[0].plot(
                result["history"]["val_miou"],
                color=colors[idx],
                linewidth=2,
                label=labels[idx],
            )
            axes[1].plot(
                result["history"]["train_loss"],
                color=colors[idx],
                linewidth=2,
                label=labels[idx],
            )

        held_out = [result["test_metrics"]["miou"] for result in results]
        axes[2].bar(labels, held_out, color=colors)

        axes[0].set_title(f"{title_prefix}: Validation mIoU")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("mIoU")
        axes[0].grid(alpha=0.3)
        axes[0].legend()

        axes[1].set_title(f"{title_prefix}: Training Loss")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Loss")
        axes[1].grid(alpha=0.3)
        axes[1].legend()

        axes[2].set_title(f"{title_prefix}: Held-out Test mIoU")
        axes[2].set_ylabel("mIoU")
        axes[2].grid(alpha=0.3, axis="y")
        axes[2].tick_params(axis="x", rotation=20)

        fig.tight_layout()
        fig.savefig(output_dir / out_name, dpi=150, bbox_inches="tight")
        plt.close(fig)

    if exp1_results:
        exp1_labels = [f"{r['config']['n_points']} pts" for r in exp1_results]
        plot_result_group(exp1_results, "Experiment 1", "exp1_curves.png", exp1_labels)

    if exp2_results:
        exp2_labels = [
            "Partial CE" if not r["config"]["use_focal"] else f"Focal (gamma={r['config']['gamma']})"
            for r in exp2_results
        ]
        plot_result_group(exp2_results, "Experiment 2", "exp2_curves.png", exp2_labels)


def label_to_rgb(lbl_np: np.ndarray) -> np.ndarray:
    rgb = np.zeros((*lbl_np.shape, 3), dtype=np.uint8)
    for cls_idx, color in enumerate(LANDCOVER_COLORS):
        rgb[lbl_np == cls_idx] = color
    return rgb


def denormalize_image(image_tensor: torch.Tensor) -> np.ndarray:
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    image = image_tensor.cpu() * std + mean
    image = image.clamp(0, 1).permute(1, 2, 0).numpy()
    return (image * 255).astype(np.uint8)


@torch.no_grad()
def maybe_plot_qualitative_predictions(
    output_dir: Path,
    dataset_root: Path,
    best_result: Optional[Dict[str, object]],
    image_size: Optional[int],
    device: torch.device,
) -> None:
    if plt is None or best_result is None:
        return

    test_ds = PreparedLandCoverDataset(
        dataset_root=dataset_root,
        split="test",
        n_points=int(best_result["config"]["n_points"]),
        point_strategy=str(best_result["config"].get("point_strategy", "uniform")),
        augment=False,
        image_size=image_size,
    )
    sample_count = min(4, len(test_ds))
    sample_indices = list(range(sample_count))
    batch = [test_ds[idx] for idx in sample_indices]

    images = torch.stack([item["image"] for item in batch]).to(device)
    full_labels = [item["full_label"].numpy() for item in batch]

    model = build_model(num_classes=NUM_CLASSES, pretrained=False).to(device)
    checkpoint = torch.load(best_result["checkpoint"], map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    preds = model(images).argmax(dim=1).cpu().numpy()

    fig, axes = plt.subplots(sample_count, 3, figsize=(11, 3 * sample_count))
    if sample_count == 1:
        axes = np.expand_dims(axes, axis=0)
    fig.suptitle("Held-out Test Predictions: RGB | Ground Truth | Prediction", fontsize=12)

    for row_idx, item in enumerate(batch):
        axes[row_idx, 0].imshow(denormalize_image(item["image"]))
        axes[row_idx, 0].set_title("RGB Patch")
        axes[row_idx, 1].imshow(label_to_rgb(full_labels[row_idx]))
        axes[row_idx, 1].set_title("Dense Mask")
        axes[row_idx, 2].imshow(label_to_rgb(preds[row_idx]))
        axes[row_idx, 2].set_title("Prediction")
        for ax in axes[row_idx]:
            ax.axis("off")

    fig.tight_layout()
    fig.savefig(output_dir / "qualitative_predictions.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def build_profiles(args: argparse.Namespace) -> Tuple[List[int], List[Dict[str, object]]]:
    if args.quick:
        point_densities = [10, 100]
        exp2_configs = [
            {"exp_name": "exp2_partial_ce", "use_focal": False, "gamma": 0.0},
            {"exp_name": "exp2_focal_gamma_2_0", "use_focal": True, "gamma": 2.0},
        ]
    else:
        point_densities = [10, 50, 100, 200, 500]
        exp2_configs = [
            {"exp_name": "exp2_partial_ce", "use_focal": False, "gamma": 0.0},
            {"exp_name": "exp2_focal_gamma_0_5", "use_focal": True, "gamma": 0.5},
            {"exp_name": "exp2_focal_gamma_2_0", "use_focal": True, "gamma": 2.0},
        ]
    return point_densities, exp2_configs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run point-supervised segmentation experiments on a real LandCover.ai subset."
    )
    parser.add_argument(
        "--dataset-root",
        default=str(DEFAULT_DATASET_ROOT),
        help="Prepared dataset root containing manifest.csv and split image/mask folders.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="Directory for checkpoints, plots, and result summaries.",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run a smaller verification profile with fewer experiment variants and epochs.",
    )
    parser.add_argument(
        "--experiment",
        choices=["all", "exp1", "exp2"],
        default="all",
        help="Select which experiment group to run.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Override epoch count for each experiment.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Override batch size.",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        default=None,
        help="Optional resize applied after loading the prepared patches.",
    )
    parser.add_argument(
        "--pretrained",
        action="store_true",
        help="Attempt to use ImageNet-pretrained encoder weights when available.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(SEED)

    dataset_root = resolve_path(args.dataset_root, SCRIPT_DIR)
    output_dir = resolve_path(args.output_dir, SCRIPT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest_rows = load_manifest(dataset_root)
    split_counts: Dict[str, int] = {}
    for row in manifest_rows:
        split_counts[row["split"]] = split_counts.get(row["split"], 0) + 1

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print(f"Dataset root: {dataset_root}")
    print(f"Prepared split counts: {split_counts}")

    if args.quick:
        n_epochs = args.epochs or 2
        batch_size = args.batch_size or 8
    else:
        n_epochs = args.epochs or 5
        batch_size = args.batch_size or 8

    point_densities, exp2_configs = build_profiles(args)
    summary_rows: List[Dict[str, object]] = []
    exp1_results: List[Dict[str, object]] = []
    exp2_results: List[Dict[str, object]] = []

    if args.experiment in {"all", "exp1"}:
        for n_points in point_densities:
            config = {
                "exp_name": f"exp1_npts_{n_points}",
                "n_points": n_points,
                "point_strategy": "uniform",
                "use_focal": False,
                "gamma": 0.0,
                "lr": 3e-4,
                "pretrained": args.pretrained,
                "model": "Unet(mobilenet_v2)",
            }
            result = run_experiment(
                dataset_root=dataset_root,
                config=config,
                output_dir=output_dir,
                device=device,
                n_epochs=n_epochs,
                batch_size=batch_size,
                image_size=args.image_size,
            )
            exp1_results.append(result)
            summary_rows.append(
                {
                    "experiment": "exp1",
                    "variant": f"n_points={n_points}",
                    "best_val_miou": f"{result['best_val_miou']:.4f}",
                    "test_miou": f"{result['test_metrics']['miou']:.4f}",
                    "test_pixel_acc": f"{result['test_metrics']['pixel_acc']:.4f}",
                    "best_epoch": result["best_epoch"],
                    "checkpoint": result["checkpoint"],
                }
            )

    if args.experiment in {"all", "exp2"}:
        for config_override in exp2_configs:
            config = {
                "n_points": 100,
                "point_strategy": "uniform",
                "lr": 3e-4,
                "pretrained": args.pretrained,
                "model": "Unet(mobilenet_v2)",
                **config_override,
            }
            result = run_experiment(
                dataset_root=dataset_root,
                config=config,
                output_dir=output_dir,
                device=device,
                n_epochs=n_epochs,
                batch_size=batch_size,
                image_size=args.image_size,
            )
            exp2_results.append(result)
            summary_rows.append(
                {
                    "experiment": "exp2",
                    "variant": config["exp_name"],
                    "best_val_miou": f"{result['best_val_miou']:.4f}",
                    "test_miou": f"{result['test_metrics']['miou']:.4f}",
                    "test_pixel_acc": f"{result['test_metrics']['pixel_acc']:.4f}",
                    "best_epoch": result["best_epoch"],
                    "checkpoint": result["checkpoint"],
                }
            )

    save_results(exp1_results, output_dir / "exp1_results.json")
    save_results(exp2_results, output_dir / "exp2_results.json")
    save_summary_csv(summary_rows, output_dir / "summary.csv")
    maybe_plot_histories(output_dir, exp1_results, exp2_results)

    best_result = None
    if exp1_results:
        best_result = max(exp1_results, key=lambda item: item["test_metrics"]["miou"])
    elif exp2_results:
        best_result = max(exp2_results, key=lambda item: item["test_metrics"]["miou"])
    maybe_plot_qualitative_predictions(
        output_dir=output_dir,
        dataset_root=dataset_root,
        best_result=best_result,
        image_size=args.image_size,
        device=device,
    )

    print("\nSummary")
    print("-" * 72)
    for row in summary_rows:
        print(
            f"{row['experiment']:>4} | {row['variant']:<24} | "
            f"test_miou={row['test_miou']} | epoch={row['best_epoch']}"
        )
    print(f"\nArtifacts saved under: {output_dir.resolve()}")


if __name__ == "__main__":
    main()

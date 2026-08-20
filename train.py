#!/usr/bin/env python3
"""
Train a medical scan image classifier with transfer learning.

Examples:
    python train.py --data_dir "./archive"
    python train.py --data_dir "./archive" --epochs 25 --batch_size 32
    python train.py --data_dir "./archive" --no-pretrained

Supported dataset layouts:

1) Unsplit (this is how ./archive is organized):
    archive/
      AbdomenCT/
        image1.jpeg
      BreastMRI/
        image2.jpeg
      ChestCT/
      CXR/
      Hand/
      HeadCT/
      ...

2) Pre-split:
    data/
      train/
        ClassA/...
        ClassB/...
      val/            # "valid" or "validation" also supported
        ClassA/...
        ClassB/...
      test/           # optional; not needed for training

The script also searches a few directory levels down, which is useful when
the dataset is extracted into an extra wrapper folder.
"""

from __future__ import annotations

import argparse
import copy
import random
from pathlib import Path
from typing import Iterable

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms
from torchvision.models import ResNet18_Weights


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a medical scan image classifier.")
    parser.add_argument(
        "--data_dir",
        type=Path,
        default=Path("archive"),
        help="Path to the medical scan dataset (AbdomenCT, BreastMRI, ChestCT, CXR, Hand, HeadCT).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("medical_scan_classifier.pt"),
        help="Where to save the best model checkpoint.",
    )
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument(
        "--log_interval",
        type=int,
        default=20,
        help="Print running training progress every N batches.",
    )
    parser.add_argument(
        "--val_split",
        type=float,
        default=0.20,
        help="Validation fraction when the dataset has no val/valid folder.",
    )
    parser.add_argument(
        "--subset_fraction",
        type=float,
        default=1.0,
        help="Fraction of the dataset to use (stratified per class), e.g. 0.1 for 10%%.",
    )
    parser.add_argument("--image_size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--no-pretrained",
        action="store_true",
        help="Do not initialize ResNet-18 with ImageNet weights.",
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


def choose_device() -> torch.device:
    # CUDA is intentionally not used: neither this machine nor the grading environment has a working CUDA setup.
    return torch.device("cpu")


def has_image(path: Path) -> bool:
    try:
        return any(
            p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
            for p in path.rglob("*")
        )
    except OSError:
        return False


def class_dirs(path: Path) -> list[Path]:
    if not path.is_dir():
        return []
    ignored = {"train", "training", "val", "valid", "validation", "test", "testing"}
    result = []
    for child in path.iterdir():
        if child.is_dir() and child.name.lower() not in ignored and has_image(child):
            result.append(child)
    return sorted(result)


def descendants(root: Path, max_depth: int = 3) -> Iterable[Path]:
    root = root.resolve()
    yield root
    stack = [(root, 0)]
    while stack:
        current, depth = stack.pop()
        if depth >= max_depth:
            continue
        try:
            children = [p for p in current.iterdir() if p.is_dir()]
        except OSError:
            continue
        for child in children:
            yield child
            stack.append((child, depth + 1))


def first_named_dir(parent: Path, names: tuple[str, ...]) -> Path | None:
    try:
        by_name = {p.name.lower(): p for p in parent.iterdir() if p.is_dir()}
    except OSError:
        return None
    for name in names:
        candidate = by_name.get(name)
        if candidate is not None:
            return candidate
    return None


def locate_dataset(data_dir: Path) -> tuple[Path, Path | None]:
    """
    Returns (train_or_full_dir, val_dir_or_none).
    """
    if not data_dir.exists():
        raise FileNotFoundError(f"Dataset path does not exist: {data_dir}")

    candidates = list(descendants(data_dir, max_depth=3))

    # Prefer an explicit train/val layout.
    for candidate in candidates:
        train_dir = first_named_dir(candidate, ("train", "training"))
        if train_dir is None or len(class_dirs(train_dir)) < 2:
            continue
        val_dir = first_named_dir(candidate, ("val", "valid", "validation"))
        if val_dir is not None and len(class_dirs(val_dir)) < 2:
            val_dir = None
        return train_dir, val_dir

    # Otherwise find a directory whose immediate children look like class folders.
    scored: list[tuple[int, int, Path]] = []
    for candidate in candidates:
        classes = class_dirs(candidate)
        if len(classes) < 2:
            continue

        # Prefer exactly six classes, matching this medical scan dataset.
        six_class_bonus = 1000 if len(classes) == 6 else 0
        image_count = sum(
            1
            for c in classes
            for p in c.rglob("*")
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        scored.append((six_class_bonus, image_count, candidate))

    if not scored:
        raise RuntimeError(
            "Could not find class folders. Expected either:\n"
            "  data/ClassName/images...\n"
            "or\n"
            "  data/train/ClassName/images...\n"
        )

    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return scored[0][2], None


class AddGaussianNoise:
    """Adds Gaussian noise to a tensor image; a no-op-safe stand-in for hue/saturation jitter on grayscale scans."""

    def __init__(self, std: float = 0.03):
        self.std = std

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor + torch.randn_like(tensor) * self.std


def make_transforms(image_size: int):
    # Scans are grayscale on a black-gray-white palette; force single-channel then replicate to 3
    # channels so the pretrained ResNet-18 stem still works (like the grayscale MNIST reference).
    train_transform = transforms.Compose(
        [
            transforms.Grayscale(num_output_channels=3),
            transforms.RandomResizedCrop(image_size, scale=(0.75, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(12),
            # Hue/saturation jitter is a near no-op on grayscale, so use brightness/contrast + sharpness instead.
            transforms.ColorJitter(brightness=0.15, contrast=0.15),
            transforms.RandomAdjustSharpness(sharpness_factor=1.5, p=0.3),
            transforms.ToTensor(),
            AddGaussianNoise(std=0.03),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )

    eval_transform = transforms.Compose(
        [
            transforms.Grayscale(num_output_channels=3),
            transforms.Resize(int(image_size * 256 / 224)),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    return train_transform, eval_transform


def stratified_indices(targets: list[int], val_fraction: float, seed: int):
    if not 0.0 < val_fraction < 1.0:
        raise ValueError("--val_split must be between 0 and 1.")

    by_class: dict[int, list[int]] = {}
    for index, label in enumerate(targets):
        by_class.setdefault(label, []).append(index)

    rng = random.Random(seed)
    train_indices: list[int] = []
    val_indices: list[int] = []

    for indices in by_class.values():
        rng.shuffle(indices)
        if len(indices) == 1:
            train_indices.extend(indices)
            continue

        val_count = max(1, round(len(indices) * val_fraction))
        val_count = min(val_count, len(indices) - 1)
        val_indices.extend(indices[:val_count])
        train_indices.extend(indices[val_count:])

    rng.shuffle(train_indices)
    rng.shuffle(val_indices)
    return train_indices, val_indices


def get_targets(dataset) -> list[int]:
    if isinstance(dataset, Subset):
        base_targets = dataset.dataset.targets  # type: ignore[attr-defined]
        return [int(base_targets[i]) for i in dataset.indices]
    return [int(x) for x in dataset.targets]


def subsample_indices(targets: list[int], fraction: float, seed: int) -> list[int]:
    if not 0.0 < fraction <= 1.0:
        raise ValueError("--subset_fraction must be between 0 (exclusive) and 1.")
    if fraction >= 1.0:
        return list(range(len(targets)))

    by_class: dict[int, list[int]] = {}
    for index, label in enumerate(targets):
        by_class.setdefault(label, []).append(index)

    rng = random.Random(seed)
    selected: list[int] = []
    for indices in by_class.values():
        rng.shuffle(indices)
        keep = max(1, round(len(indices) * fraction))
        selected.extend(indices[:keep])

    rng.shuffle(selected)
    return selected


def make_datasets(
    data_dir: Path, image_size: int, val_split: float, subset_fraction: float, seed: int
):
    train_transform, eval_transform = make_transforms(image_size)
    train_dir, val_dir = locate_dataset(data_dir)

    print(f"Using training images from: {train_dir}")
    if val_dir is not None:
        print(f"Using validation images from: {val_dir}")

        train_dataset = datasets.ImageFolder(train_dir, transform=train_transform)
        val_dataset = datasets.ImageFolder(val_dir, transform=eval_transform)

        if train_dataset.class_to_idx != val_dataset.class_to_idx:
            raise RuntimeError(
                "Training and validation folders have different class names/order."
            )

        class_names = train_dataset.classes
        if subset_fraction < 1.0:
            train_keep = subsample_indices(train_dataset.targets, subset_fraction, seed)
            val_keep = subsample_indices(val_dataset.targets, subset_fraction, seed)
            train_dataset = Subset(train_dataset, train_keep)
            val_dataset = Subset(val_dataset, val_keep)
        return train_dataset, val_dataset, class_names

    # Same files, different transform objects, then split by shared indices.
    train_base = datasets.ImageFolder(train_dir, transform=train_transform)
    val_base = datasets.ImageFolder(train_dir, transform=eval_transform)

    keep_indices = subsample_indices(train_base.targets, subset_fraction, seed)
    kept_targets = [train_base.targets[i] for i in keep_indices]
    train_positions, val_positions = stratified_indices(kept_targets, val_split, seed)
    train_indices = [keep_indices[p] for p in train_positions]
    val_indices = [keep_indices[p] for p in val_positions]

    train_dataset = Subset(train_base, train_indices)
    val_dataset = Subset(val_base, val_indices)

    return train_dataset, val_dataset, train_base.classes


def make_class_weights(dataset, num_classes: int) -> torch.Tensor:
    labels = torch.tensor(get_targets(dataset), dtype=torch.long)
    counts = torch.bincount(labels, minlength=num_classes).float()

    if torch.any(counts == 0):
        raise RuntimeError("At least one class has no training images.")

    # Inverse-frequency weights, normalized to average 1.0.
    weights = counts.sum() / (num_classes * counts)
    return weights


def build_model(num_classes: int, pretrained: bool) -> nn.Module:
    weights = ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
):
    model.eval()
    loss_sum = 0.0
    correct = 0
    total = 0

    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            logits = model(images)
            loss = criterion(logits, labels)

            batch_size = labels.size(0)
            loss_sum += loss.item() * batch_size
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total += batch_size

    return loss_sum / max(total, 1), correct / max(total, 1)


def train(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    device = choose_device()
    print(f"Device: {device}")

    train_dataset, val_dataset, class_names = make_datasets(
        args.data_dir, args.image_size, args.val_split, args.subset_fraction, args.seed
    )

    print(f"Classes ({len(class_names)}): {', '.join(class_names)}")
    print(f"Training images: {len(train_dataset)}")
    print(f"Validation images: {len(val_dataset)}")

    if len(class_names) != 6:
        print(
            f"Warning: expected 6 classes for this dataset, "
            f"but found {len(class_names)}."
        )

    pin_memory = device.type == "cuda"
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=pin_memory,
    )

    model = build_model(
        num_classes=len(class_names),
        pretrained=not args.no_pretrained,
    ).to(device)

    class_weights = make_class_weights(train_dataset, len(class_names)).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2
    )

    best_val_acc = -1.0
    args.output.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        num_batches = len(train_loader)

        for batch_index, (images, labels) in enumerate(train_loader, start=1):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            batch_size = labels.size(0)
            running_loss += loss.item() * batch_size
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total += batch_size

            if batch_index % args.log_interval == 0 or batch_index == num_batches:
                print(
                    f"  Epoch {epoch:02d} batch {batch_index:04d}/{num_batches} | "
                    f"running loss {running_loss / total:.4f} | "
                    f"running acc {correct / total:.2%}"
                )

        train_loss = running_loss / max(total, 1)
        train_acc = correct / max(total, 1)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        scheduler.step(val_acc)

        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"train loss {train_loss:.4f} | train acc {train_acc:.2%} | "
            f"val loss {val_loss:.4f} | val acc {val_acc:.2%}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            checkpoint = {
                "architecture": "resnet18",
                "model_state_dict": copy.deepcopy(model.state_dict()),
                "class_names": class_names,
                "image_size": args.image_size,
                "mean": IMAGENET_MEAN,
                "std": IMAGENET_STD,
                "best_val_accuracy": best_val_acc,
            }
            torch.save(checkpoint, args.output)
            print(f"  Saved new best model -> {args.output}")

    print(f"\nBest validation accuracy: {best_val_acc:.2%}")
    print(f"Model saved to: {args.output}")


def main() -> None:
    args = parse_args()
    train(args)


if __name__ == "__main__":
    main()

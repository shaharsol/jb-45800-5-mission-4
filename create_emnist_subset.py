#!/usr/bin/env python3
"""
Create a balanced, repository-friendly EMNIST Letters dataset.

This script:
1. Reads the original 88,800 EMNIST Letters training samples (all 26 classes)
2. Creates a balanced train/test split with no overlap
3. Ensures test set includes all 26 classes
4. Outputs to emnist01/ directory

Target split:
- Training: ~70,600 samples (~2,700 per class)
- Testing: ~18,200 samples (~700 per class)
"""

import numpy as np
from pathlib import Path
import argparse

PROJECT_ROOT = Path(__file__).resolve().parent
IMAGE_SIZE = 28
NUM_CLASSES = 26


def load_csv(path: Path):
    """Load an EMNIST CSV file: each row is label, pixel_0, ..., pixel_783."""
    if not path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {path}")
    
    data = np.loadtxt(path, delimiter=",", dtype=np.float32)
    
    if data.ndim == 1:
        data = data.reshape(1, -1)
    
    expected_columns = IMAGE_SIZE * IMAGE_SIZE + 1
    if data.shape[1] != expected_columns:
        raise ValueError(
            f"Expected {expected_columns} columns in {path}, "
            f"found {data.shape[1]}."
        )
    
    return data


def create_balanced_split(data, test_size_per_class=700, seed=42):
    """
    Split data into balanced train/test sets with no overlap.
    
    Args:
        data: Full dataset (N x 785) where first column is label
        test_size_per_class: Number of test samples per class
        seed: Random seed for reproducibility
    
    Returns:
        train_data, test_data
    """
    np.random.seed(seed)
    
    labels = data[:, 0].astype(np.int64)
    unique_labels = np.unique(labels)
    
    print(f"Found {len(unique_labels)} unique classes: {unique_labels}")
    
    train_indices = []
    test_indices = []
    
    for label in unique_labels:
        # Get all indices for this class
        class_indices = np.where(labels == label)[0]
        n_samples = len(class_indices)
        
        print(f"  Class {label}: {n_samples} samples", end="")
        
        # Verify we have enough samples
        if n_samples < test_size_per_class:
            raise ValueError(
                f"Class {label} has only {n_samples} samples, "
                f"need at least {test_size_per_class} for test set."
            )
        
        # Shuffle and split
        np.random.shuffle(class_indices)
        test_idx = class_indices[:test_size_per_class]
        train_idx = class_indices[test_size_per_class:]
        
        train_indices.extend(train_idx)
        test_indices.extend(test_idx)
        
        print(f" -> {len(train_idx)} train, {len(test_idx)} test")
    
    train_data = data[train_indices]
    test_data = data[test_indices]
    
    return train_data, test_data


def main():
    parser = argparse.ArgumentParser(
        description="Create balanced EMNIST Letters dataset."
    )
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=PROJECT_ROOT / "emnist01",
        help="Source directory containing original EMNIST data",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "emnist01",
        help="Output directory for balanced dataset",
    )
    parser.add_argument(
        "--test-size-per-class",
        type=int,
        default=700,
        help="Number of test samples per class",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed",
    )
    
    args = parser.parse_args()
    
    source_dir = args.source_dir
    output_dir = args.output_dir
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load the original training data (has all 26 classes)
    print("\n=== EMNIST Letters Dataset Preparation ===\n")
    print(f"Loading original dataset from {source_dir}...")
    
    source_train_path = source_dir / "emnist-letters-train.csv"
    if not source_train_path.is_file():
        raise FileNotFoundError(f"Source training file not found: {source_train_path}")
    
    original_data = load_csv(source_train_path)
    print(f"Loaded {len(original_data)} samples from original training data\n")
    
    # Create balanced split
    print("Creating balanced train/test split...")
    train_data, test_data = create_balanced_split(
        original_data,
        test_size_per_class=args.test_size_per_class,
        seed=args.seed,
    )
    
    print(f"\n=== Dataset Summary ===")
    print(f"Total training samples: {len(train_data)}")
    print(f"Total test samples: {len(test_data)}")
    print(f"Total dataset size: {len(train_data) + len(test_data)}")
    
    # Verify class distribution
    print(f"\n=== Class Distribution ===")
    
    print("\nTrain set:")
    train_labels = train_data[:, 0].astype(np.int64)
    for label in sorted(np.unique(train_labels)):
        count = np.sum(train_labels == label)
        print(f"  Class {label}: {count} samples")
    
    print("\nTest set:")
    test_labels = test_data[:, 0].astype(np.int64)
    for label in sorted(np.unique(test_labels)):
        count = np.sum(test_labels == label)
        print(f"  Class {label}: {count} samples")
    
    # Verify no overlap
    train_indices_set = set(train_data[:, 0].astype(np.int64))
    test_indices_set = set(test_data[:, 0].astype(np.int64))
    
    if train_indices_set != test_indices_set:
        print("\n⚠️  WARNING: Train and test sets don't have the same classes!")
        print(f"   Train classes: {sorted(train_indices_set)}")
        print(f"   Test classes: {sorted(test_indices_set)}")
    else:
        print("\n✓ All 26 classes present in both train and test sets")
    
    # Save balanced datasets
    print(f"\n=== Saving Balanced Datasets ===")
    
    output_train_path = output_dir / "emnist-letters-train.csv"
    output_test_path = output_dir / "emnist-letters-test.csv"
    
    print(f"Saving training data to {output_train_path}...")
    np.savetxt(
        str(output_train_path),
        train_data,
        fmt="%.0f" + ",%.0f" * (train_data.shape[1] - 1),
        delimiter=",",
    )
    
    print(f"Saving test data to {output_test_path}...")
    np.savetxt(
        str(output_test_path),
        test_data,
        fmt="%.0f" + ",%.0f" * (test_data.shape[1] - 1),
        delimiter=",",
    )
    
    # Calculate final dataset size
    train_size_mb = output_train_path.stat().st_size / (1024 * 1024)
    test_size_mb = output_test_path.stat().st_size / (1024 * 1024)
    total_size_mb = train_size_mb + test_size_mb
    
    print(f"\n=== File Sizes ===")
    print(f"Training CSV: {train_size_mb:.2f} MB")
    print(f"Test CSV: {test_size_mb:.2f} MB")
    print(f"Total: {total_size_mb:.2f} MB")
    
    print(f"\n✓ Dataset preparation complete!")
    print(f"  Original dataset: {len(original_data)} samples")
    print(f"  New training set: {len(train_data)} samples (~{len(train_data) / NUM_CLASSES:.0f} per class)")
    print(f"  New test set: {len(test_data)} samples (~{len(test_data) / NUM_CLASSES:.0f} per class)")


if __name__ == "__main__":
    main()

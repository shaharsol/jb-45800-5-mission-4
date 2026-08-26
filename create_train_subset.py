#!/usr/bin/env python3
"""
Create a balanced subset of EMNIST Letters training data.

Reads the original large training CSV and creates a smaller version where:
- All 26 classes are represented
- Each class has exactly 1,500 samples
- Total: 39,000 samples
- Result is < 100 MB for GitHub compatibility
- Uses seed 42 for reproducibility
"""

import numpy as np
from pathlib import Path
import shutil

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "emnist01"
ORIGINAL_TRAIN = DATA_DIR / "emnist-letters-train.csv"
SUBSET_TRAIN = DATA_DIR / "emnist-letters-train.csv"
BACKUP_TRAIN = DATA_DIR / "emnist-letters-train.csv.backup"

NUM_CLASSES = 26
SAMPLES_PER_CLASS = 1500
SEED = 42


def create_balanced_subset():
    """Create balanced training subset with seed 42."""
    
    print("=" * 70)
    print("EMNIST LETTERS - BALANCED SUBSET CREATION")
    print("=" * 70)
    print()
    
    # Check if original file exists
    if not ORIGINAL_TRAIN.exists():
        print(f"ERROR: {ORIGINAL_TRAIN} not found!")
        return False
    
    print(f"1. Reading original training data: {ORIGINAL_TRAIN}")
    original_size_mb = ORIGINAL_TRAIN.stat().st_size / (1024 * 1024)
    print(f"   Original file size: {original_size_mb:.2f} MB")
    
    # Load the original data
    print(f"\n2. Loading CSV data...")
    data = np.loadtxt(ORIGINAL_TRAIN, delimiter=",", dtype=np.float32)
    
    if data.ndim == 1:
        data = data.reshape(1, -1)
    
    print(f"   Total rows in original: {len(data)}")
    print(f"   Columns per row: {data.shape[1]}")
    
    # Extract labels (first column)
    labels = data[:, 0].astype(np.int64)
    unique_labels, counts = np.unique(labels, return_counts=True)
    
    print(f"\n3. Original class distribution:")
    for label, count in zip(unique_labels, counts):
        print(f"   Class {label:2d}: {count:5d} samples")
    
    # Create balanced subset
    print(f"\n4. Creating balanced subset (seed={SEED})...")
    print(f"   Target: {SAMPLES_PER_CLASS} samples per class × {NUM_CLASSES} classes = {NUM_CLASSES * SAMPLES_PER_CLASS} total")
    
    np.random.seed(SEED)
    
    subset_indices = []
    
    for class_label in range(1, NUM_CLASSES + 1):
        class_mask = labels == class_label
        class_indices = np.where(class_mask)[0]
        
        if len(class_indices) < SAMPLES_PER_CLASS:
            print(f"   ERROR: Class {class_label} has only {len(class_indices)} samples, need {SAMPLES_PER_CLASS}")
            return False
        
        # Randomly select SAMPLES_PER_CLASS from this class
        selected = np.random.choice(class_indices, SAMPLES_PER_CLASS, replace=False)
        subset_indices.extend(selected)
    
    subset_indices = np.array(subset_indices)
    print(f"   Selected {len(subset_indices)} samples")
    
    # Extract subset data
    subset_data = data[subset_indices]
    
    # Verify subset
    print(f"\n5. Verifying subset...")
    subset_labels = subset_data[:, 0].astype(np.int64)
    subset_unique, subset_counts = np.unique(subset_labels, return_counts=True)
    
    print(f"   Subset total rows: {len(subset_data)}")
    print(f"   Subset unique classes: {len(subset_unique)}")
    print(f"   Subset class distribution:")
    for label, count in zip(subset_unique, subset_counts):
        print(f"     Class {label:2d}: {count:5d} samples")
    
    # Check all classes have exactly SAMPLES_PER_CLASS
    if not all(count == SAMPLES_PER_CLASS for count in subset_counts):
        print("   ERROR: Not all classes have exactly {} samples!".format(SAMPLES_PER_CLASS))
        return False
    
    if len(subset_unique) != NUM_CLASSES:
        print(f"   ERROR: Expected {NUM_CLASSES} classes, got {len(subset_unique)}")
        return False
    
    print(f"   ✓ All {NUM_CLASSES} classes have exactly {SAMPLES_PER_CLASS} samples each")
    
    # Create backup of original
    if ORIGINAL_TRAIN.exists() and not BACKUP_TRAIN.exists():
        print(f"\n6. Creating backup...")
        shutil.copy2(ORIGINAL_TRAIN, BACKUP_TRAIN)
        print(f"   Backup saved to: {BACKUP_TRAIN}")
    
    # Save subset
    print(f"\n7. Saving balanced subset to: {SUBSET_TRAIN}")
    np.savetxt(
        SUBSET_TRAIN,
        subset_data,
        fmt="%.0f" + ",%.0f" * (subset_data.shape[1] - 1),
        delimiter=","
    )
    
    # Verify file size
    new_size_mb = SUBSET_TRAIN.stat().st_size / (1024 * 1024)
    print(f"   New file size: {new_size_mb:.2f} MB")
    
    if new_size_mb > 100:
        print(f"   ERROR: File is still over 100 MB!")
        return False
    
    print(f"   ✓ File is under 100 MB (GitHub compatible)")
    
    # Size reduction summary
    reduction = (1 - new_size_mb / original_size_mb) * 100
    print(f"\n8. Summary:")
    print(f"   Original size: {original_size_mb:.2f} MB")
    print(f"   New size: {new_size_mb:.2f} MB")
    print(f"   Reduction: {reduction:.1f}%")
    print(f"   Training samples: {len(subset_data)}")
    print(f"   Classes: {len(subset_unique)}")
    
    print("\n" + "=" * 70)
    print("SUCCESS: Balanced subset created and verified")
    print("=" * 70)
    
    return True


if __name__ == "__main__":
    success = create_balanced_subset()
    exit(0 if success else 1)

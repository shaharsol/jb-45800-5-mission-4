#!/usr/bin/env python3
"""
Verification script to ensure all components are working.
Runs end-to-end tests without training full models.
"""

import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent


def check_file_exists(path, description):
    """Check if a file exists."""
    path = Path(path) if isinstance(path, str) else path
    exists = path.is_file()
    status = "[OK]" if exists else "[FAIL]"
    size = f"{path.stat().st_size / (1024*1024):.1f}MB" if exists else "N/A"
    print(f"  {status} {description:<40} {size:>10}")
    return exists


def run_command(cmd, description, timeout=60):
    """Run a command and check if it succeeds."""
    print(f"\n  Testing: {description}")
    try:
        result = subprocess.run(
            cmd,
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        if result.returncode == 0:
            print(f"  [OK] {description}")
            return True
        else:
            print(f"  [FAIL] {description}")
            print(f"       Error: {result.stderr[:200]}")
            return False
    except subprocess.TimeoutExpired:
        print(f"  [FAIL] {description} (timeout)")
        return False
    except Exception as e:
        print(f"  [FAIL] {description}")
        print(f"       Error: {str(e)[:200]}")
        return False


def main():
    print("\n" + "="*70)
    print("EMNIST PROJECT - VERIFICATION CHECKLIST")
    print("="*70)
    
    all_pass = True
    
    # 1. Check files exist
    print("\n1. FILE STRUCTURE")
    print("-" * 70)
    
    files_to_check = [
        ("train.py", "Training script"),
        ("predict.py", "Prediction script"),
        ("create_emnist_subset.py", "Dataset preparation script"),
        ("create_examples.py", "Example generator script"),
        ("run_experiments.py", "Experiment runner"),
        ("requirements.txt", "Python dependencies"),
        ("README.md", "README documentation"),
        ("EXPERIMENTS.md", "Experiments report"),
        ("IMPLEMENTATION_SUMMARY.md", "Implementation summary"),
        (".gitignore", "Git ignore rules"),
        ("emnist01/emnist-letters-train.csv", "Training dataset"),
        ("emnist01/emnist-letters-test.csv", "Test dataset"),
        ("examples/A.png", "Example image A"),
        ("examples/B.png", "Example image B"),
        ("examples/Z.png", "Example image Z"),
    ]
    
    for file_path, description in files_to_check:
        if not check_file_exists(file_path, description):
            all_pass = False
    
    # 2. Check dependencies
    print("\n2. PYTHON DEPENDENCIES")
    print("-" * 70)
    
    dependencies = ["numpy", "torch", "PIL", "matplotlib"]
    for dep in dependencies:
        try:
            __import__(dep)
            print(f"  [OK] {dep:<20} installed")
        except ImportError:
            print(f"  [FAIL] {dep:<20} NOT installed")
            all_pass = False
    
    # 3. Test training
    print("\n3. TRAINING TEST (quick, 1 epoch)")
    print("-" * 70)
    
    if not run_command(
        ["python3", "train.py", "--epochs", "1", "--batch-size", "512"],
        "Train with default config",
        timeout=120
    ):
        all_pass = False
    
    # 4. Test prediction
    print("\n4. PREDICTION TEST")
    print("-" * 70)
    
    for letter in ["A", "B", "Z"]:
        if not run_command(
            ["python3", "predict.py", f"examples/{letter}.png"],
            f"Predict on example {letter}.png",
            timeout=30
        ):
            all_pass = False
    
    # 5. Test model with --wider flag
    print("\n5. ARCHITECTURE VARIANTS")
    print("-" * 70)
    
    if not run_command(
        ["python3", "train.py", "--epochs", "1", "--wider", "--batch-size", "512"],
        "Train with --wider architecture",
        timeout=120
    ):
        all_pass = False
    
    if not run_command(
        ["python3", "train.py", "--epochs", "1", "--smaller", "--batch-size", "512"],
        "Train with --smaller architecture",
        timeout=120
    ):
        all_pass = False
    
    # Summary
    print("\n" + "="*70)
    if all_pass:
        print("[OK] ALL CHECKS PASSED - PROJECT READY")
        print("="*70)
        print("\nNext steps:")
        print("  1. Train final model:")
        print("     python train.py --wider")
        print("  2. Test predictions:")
        print("     python predict.py examples/A.png")
        print("  3. Run experiments:")
        print("     python run_experiments.py")
        return 0
    else:
        print("[FAIL] SOME CHECKS FAILED - REVIEW ABOVE")
        print("="*70)
        return 1


if __name__ == "__main__":
    sys.exit(main())

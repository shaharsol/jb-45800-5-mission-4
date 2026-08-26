#!/usr/bin/env python3
"""
Quick test of experiment runner with minimal epochs.
This verifies the setup works before running full experiments.
"""

import subprocess
import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent


def parse_test_accuracy(output):
    """Extract final test accuracy from output."""
    for line in output.split('\n'):
        if 'final_test_accuracy=' in line:
            match = re.search(r'final_test_accuracy=([\d.]+)', line)
            if match:
                return float(match.group(1))
    return None


def run_quick_exp(name, args):
    """Run experiment with minimal config."""
    print(f"\n{'='*60}")
    print(f"Quick Test: {name}")
    print(f"{'='*60}\n")
    
    cmd = ["python3", "train.py"] + args
    result = subprocess.run(cmd, cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=180)
    
    # Show last 8 lines
    for line in result.stdout.split('\n')[-8:]:
        if line.strip():
            print(line)
    
    acc = parse_test_accuracy(result.stdout)
    return acc


print("\nQUICK EXPERIMENT TEST (2 epochs each)\n")

# Test each experiment type
tests = [
    ("baseline", ["--epochs", "2"]),
    ("wider", ["--epochs", "2", "--wider"]),
    ("smaller", ["--epochs", "2", "--smaller"]),
]

for name, args in tests:
    acc = run_quick_exp(name, args)
    if acc:
        print(f"\n[OK] {name}: Test Accuracy = {acc*100:.2f}%")
    else:
        print(f"\n[WARN] {name}: Failed to parse accuracy")

print("\n[OK] Quick tests completed")

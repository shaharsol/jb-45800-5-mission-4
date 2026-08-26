#!/usr/bin/env python3
"""
Run calibration experiments and document results.

This script runs 4 key experiments:
1. Baseline (25 epochs, default architecture)
2. Quick training (10 epochs)  
3. Long training (50 epochs)
4. Wider network (larger hidden layers)

Results are saved to EXPERIMENTS.md for documentation.
"""

import subprocess
import json
import time
import re
from pathlib import Path
from datetime import datetime

PROJECT_ROOT = Path(__file__).resolve().parent


def parse_training_output(output):
    """Extract training metrics from the output."""
    metrics = {
        "final_test_accuracy": None,
        "final_validation_accuracy": None,
        "initial_validation_accuracy": None,
        "final_loss": None,
        "initial_loss": None,
    }
    
    lines = output.split('\n')
    
    # Parse epoch outputs
    epoch_lines = [l for l in lines if l.startswith('epoch=')]
    
    if epoch_lines:
        # First epoch
        first_match = re.search(r'loss=([\d.]+).*validation_accuracy=([\d.]+)', epoch_lines[0])
        if first_match:
            metrics["initial_loss"] = float(first_match.group(1))
            metrics["initial_validation_accuracy"] = float(first_match.group(2))
        
        # Last epoch
        last_match = re.search(r'loss=([\d.]+).*validation_accuracy=([\d.]+)', epoch_lines[-1])
        if last_match:
            metrics["final_loss"] = float(last_match.group(1))
            metrics["final_validation_accuracy"] = float(last_match.group(2))
    
    # Final test accuracy
    for line in lines:
        if 'final_test_accuracy=' in line:
            match = re.search(r'final_test_accuracy=([\d.]+)', line)
            if match:
                metrics["final_test_accuracy"] = float(match.group(1))
    
    return metrics


def run_experiment(name, description, args):
    """Run a single experiment."""
    print(f"\n{'='*70}")
    print(f"Experiment: {name}")
    print(f"Description: {description}")
    print(f"{'='*70}")
    
    cmd = ["python3", "train.py"] + args
    print(f"Command: {' '.join(cmd)}\n")
    
    start_time = time.time()
    
    try:
        result = subprocess.run(
            cmd,
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            timeout=900,  # 15 minute timeout
        )
        
        elapsed = time.time() - start_time
        output = result.stdout + result.stderr
        
        if result.returncode != 0:
            print(f"⚠️  Non-zero exit code: {result.returncode}")
            print(output[-500:] if len(output) > 500 else output)
        else:
            # Show last few lines
            lines = output.split('\n')
            for line in lines[-10:]:
                if line.strip():
                    print(line)
        
        metrics = parse_training_output(output)
        
        return {
            "name": name,
            "description": description,
            "args": args,
            "success": result.returncode == 0,
            "elapsed_seconds": elapsed,
            "metrics": metrics,
            "return_code": result.returncode,
        }
    
    except subprocess.TimeoutExpired:
        elapsed = time.time() - start_time
        print(f"⚠️  Experiment timed out after {elapsed:.0f}s")
        return {
            "name": name,
            "description": description,
            "args": args,
            "success": False,
            "elapsed_seconds": elapsed,
            "metrics": {},
            "error": "Timeout",
        }
    except Exception as e:
        elapsed = time.time() - start_time
        print(f"❌ Error: {e}")
        return {
            "name": name,
            "description": description,
            "args": args,
            "success": False,
            "elapsed_seconds": elapsed,
            "metrics": {},
            "error": str(e),
        }


def main():
    print("\n" + "="*70)
    print("EMNIST LETTERS - CALIBRATION EXPERIMENTS")
    print("="*70)
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    experiments = [
        {
            "name": "baseline",
            "description": "Default: 25 epochs, MLP 784→256→128→64→26, lr=0.001",
            "args": ["--epochs", "25"],
        },
        {
            "name": "quick_10_epochs",
            "description": "Quick training: 10 epochs",
            "args": ["--epochs", "10"],
        },
        {
            "name": "long_50_epochs",
            "description": "Long training: 50 epochs",
            "args": ["--epochs", "50"],
        },
        {
            "name": "wider_network",
            "description": "Wider network: 784→512→256→128→26 (25 epochs)",
            "args": ["--epochs", "25", "--wider"],
        },
    ]
    
    results = []
    for exp in experiments:
        result = run_experiment(exp["name"], exp["description"], exp["args"])
        results.append(result)
    
    # Summary
    print("\n" + "="*70)
    print("EXPERIMENT RESULTS SUMMARY")
    print("="*70)
    
    successful = [r for r in results if r["success"]]
    
    if successful:
        print("\n✓ Successful experiments:")
        print(f"{'Experiment':<25} {'Test Acc':<12} {'Val Acc':<12} {'Time (s)':<10}")
        print("-" * 70)
        
        for r in sorted(successful, key=lambda x: x["metrics"].get("final_test_accuracy", 0) or 0, reverse=True):
            test_acc = r["metrics"].get("final_test_accuracy")
            val_acc = r["metrics"].get("final_validation_accuracy")
            test_str = f"{test_acc*100:.2f}%" if test_acc else "N/A"
            val_str = f"{val_acc*100:.2f}%" if val_acc else "N/A"
            time_str = f"{r['elapsed_seconds']:.1f}"
            print(f"{r['name']:<25} {test_str:<12} {val_str:<12} {time_str:<10}")
    
    failed = [r for r in results if not r["success"]]
    if failed:
        print("\n❌ Failed experiments:")
        for r in failed:
            print(f"  - {r['name']}: {r.get('error', 'Unknown error')}")
    
    # Best experiment
    if successful:
        best = max(successful, key=lambda x: x["metrics"].get("final_test_accuracy", 0) or 0)
        print(f"\n🏆 Best experiment: {best['name']}")
        if best["metrics"].get("final_test_accuracy"):
            print(f"   Test Accuracy: {best['metrics']['final_test_accuracy']*100:.2f}%")
        if best["metrics"].get("final_validation_accuracy"):
            print(f"   Val Accuracy: {best['metrics']['final_validation_accuracy']*100:.2f}%")
        print(f"   Training Time: {best['elapsed_seconds']:.1f}s")
        print(f"   Description: {best['description']}")
    
    # Save results to JSON and Markdown
    print("\n" + "="*70)
    
    results_json = PROJECT_ROOT / "experiments_results.json"
    with open(results_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"✓ JSON results saved to: {results_json}")
    
    # Generate Markdown report
    md_content = f"""# EMNIST Letters - Calibration Experiments

**Date:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

## Experiment Results

| Experiment | Description | Test Accuracy | Val Accuracy | Time (s) | Status |
|-----------|-------------|---|---|---|---|
"""
    
    for r in results:
        test_acc = r["metrics"].get("final_test_accuracy")
        val_acc = r["metrics"].get("final_validation_accuracy")
        test_str = f"{test_acc*100:.2f}%" if test_acc else "N/A"
        val_str = f"{val_acc*100:.2f}%" if val_acc else "N/A"
        status = "✓" if r["success"] else "❌"
        md_content += f"| {r['name']} | {r['description']} | {test_str} | {val_str} | {r['elapsed_seconds']:.1f} | {status} |\n"
    
    if successful:
        best = max(successful, key=lambda x: x["metrics"].get("final_test_accuracy", 0) or 0)
        md_content += f"\n## Best Experiment\n\n**{best['name']}**\n\n"
        md_content += f"- Description: {best['description']}\n"
        if best["metrics"].get("final_test_accuracy"):
            md_content += f"- Test Accuracy: {best['metrics']['final_test_accuracy']*100:.2f}%\n"
        if best["metrics"].get("final_validation_accuracy"):
            md_content += f"- Validation Accuracy: {best['metrics']['final_validation_accuracy']*100:.2f}%\n"
        if best["metrics"].get("initial_loss") and best["metrics"].get("final_loss"):
            md_content += f"- Loss: {best['metrics']['initial_loss']:.4f} → {best['metrics']['final_loss']:.4f}\n"
        md_content += f"- Training Time: {best['elapsed_seconds']:.1f}s\n"
    
    experiments_md = PROJECT_ROOT / "EXPERIMENTS.md"
    with open(experiments_md, "w") as f:
        f.write(md_content)
    print(f"✓ Markdown report saved to: {experiments_md}")
    
    print(f"\n✓ Experiments completed at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


if __name__ == "__main__":
    main()

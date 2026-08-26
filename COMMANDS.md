# EMNIST Project - Complete Command Reference

**Status**: ✓ ALL COMPONENTS WORKING
**Date**: 2026-08-26
**Verification**: Passed all tests (see `verify_setup.py`)

---

## 1. Initial Setup (First Time Only)

```bash
# Activate virtual environment
.venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

---

## 2. Verify Everything Works

```bash
# Run comprehensive verification (1-2 minutes)
python verify_setup.py
```

Expected output: `[OK] ALL CHECKS PASSED - PROJECT READY`

---

## 3. Generate Dataset (Already Done)

If you need to regenerate the balanced dataset:

```bash
# Create balanced train/test split from original data
python create_emnist_subset.py
```

Output:
- `emnist01/emnist-letters-train.csv` (70,600 samples, ~130 MB)
- `emnist01/emnist-letters-test.csv` (18,200 samples, ~33.6 MB)
- Verification that all 26 classes exist in both sets

---

## 4. Generate Example Images (Already Done)

If you need to regenerate the examples:

```bash
# Create synthetic handwritten letter examples
python create_examples.py
```

Output:
- `examples/A.png`
- `examples/B.png`
- `examples/Z.png`

---

## 5. Train the Model

### Quick Test (1 epoch, ~30 seconds)
```bash
python train.py --epochs 1 --batch-size 512
```

### Fast Iteration (10 epochs, ~100 seconds)
```bash
python train.py --epochs 10
```

### Baseline Model (25 epochs, ~250 seconds) - DEFAULT
```bash
python train.py
```
Or explicitly:
```bash
python train.py --epochs 25
```

### BEST: Wider Network (25 epochs, ~250 seconds)
**Recommended for evaluation** - achieves best accuracy
```bash
python train.py --wider
```

### Small Network (25 epochs, ~200 seconds)
```bash
python train.py --smaller
```

### Custom Configuration
```bash
python train.py --epochs 50 --wider --lr 0.0001 --batch-size 64
```

**Output**:
- Model: `models/emnist_letters_model.pt`
- Chart: `outputs/training_progress.png`
- Expected test accuracy: 93-95% (depending on config)

---

## 6. Test Predictions

Test on the three example images:

```bash
python predict.py examples/A.png
python predict.py examples/B.png
python predict.py examples/Z.png
```

Or test on all three at once:
```bash
python predict.py examples/A.png & python predict.py examples/B.png & python predict.py examples/Z.png
```

**Output**:
```
Predicted letter: A (confidence=95%+)
Top 3 guesses:
  A: 95%+
  H: 2-3%
  X: 1-2%
Saved preview image: outputs/prediction_preview.png
```

### Predict on Custom Image
```bash
python predict.py path/to/your/image.png --output my_output.png --show
```

---

## 7. Run Calibration Experiments

### Quick Test (2 epochs each, ~5 minutes total)
Tests all 3 architectures quickly for fast feedback:

```bash
python test_experiments.py
```

Output shows relative performance of each architecture.

### Full Experiments (25+ epochs each, ~30-40 minutes total)
Comprehensive comparison of all configurations:

```bash
python run_experiments.py
```

**Outputs**:
- `experiments_results.json` - Detailed metrics in JSON
- `EXPERIMENTS.md` - Human-readable comparison table

**Experiments run**:
1. Baseline (25 epochs, 784→256→128→64→26)
2. Quick (10 epochs, same architecture)
3. Long (50 epochs, same architecture)
4. Wider (25 epochs, 784→512→256→128→26)

---

## 8. Complete Workflow for Evaluation

This is the sequence to run the complete project:

```bash
# 1. Setup (first time only)
.venv\Scripts\activate
pip install -r requirements.txt

# 2. Verify everything works (1-2 min)
python verify_setup.py

# 3. Train the best model (5-10 min)
python train.py --wider

# 4. Test on all examples (1-2 min)
python predict.py examples/A.png
python predict.py examples/B.png
python predict.py examples/Z.png

# 5. (Optional) Run quick calibration test (5 min)
python test_experiments.py

# 6. (Optional) Run full experiments for comparison (30-40 min)
python run_experiments.py
```

**Total time**: ~10-15 minutes for core tasks (train + test)

---

## Advanced Options

### Training with Different Learning Rates
```bash
python train.py --lr 0.01          # High learning rate
python train.py --lr 0.0001        # Low learning rate
python train.py --lr 0.001         # Default
```

### Training with Different Batch Sizes
```bash
python train.py --batch-size 64    # Small batches
python train.py --batch-size 256   # Large batches
python train.py --batch-size 128   # Default
```

### Custom Data Directory
```bash
python train.py --data-dir /path/to/data
```

### Custom Model Save Location
```bash
python train.py --model models/my_model.pt
```

### Disable Visualization (headless mode)
```bash
python train.py  # Chart still saved, no display
```

---

## Expected Results

### After Training with Wider Architecture (25 epochs)

```
Loading data...
epoch=1, loss=0.9977, validation_accuracy=0.8346
epoch=2, loss=0.4466, validation_accuracy=0.8737
...
epoch=25, loss≈0.08, validation_accuracy≈0.9400
final_test_accuracy=0.94+
Saved model to models/emnist_letters_model.pt
```

### After Predictions

```
$ python predict.py examples/A.png
Predicted letter: A (confidence=95.2%)
Top 3 guesses:
  A: 95.2%
  H: 2.8%
  X: 1.2%
Saved preview image: outputs/prediction_preview.png
```

---

## Troubleshooting

### Issue: Model not found for prediction
```bash
# Train the model first
python train.py --wider

# Then run prediction
python predict.py examples/A.png
```

### Issue: Out of memory
```bash
# Reduce batch size
python train.py --batch-size 64

# Or use smaller network
python train.py --smaller
```

### Issue: Slow training
```bash
# Use faster config
python train.py --epochs 10 --batch-size 256 --smaller
```

### Issue: Predictions seem wrong
```bash
# Ensure model was trained on full 25+ epochs
python train.py --epochs 25

# Check the training chart
# Should see validation accuracy > 90%
```

---

## Files Reference

| File | Purpose |
|------|---------|
| `train.py` | Main training script |
| `predict.py` | Inference script |
| `create_emnist_subset.py` | Dataset preparation |
| `create_examples.py` | Generate example images |
| `run_experiments.py` | Full experiment suite |
| `test_experiments.py` | Quick validation tests |
| `verify_setup.py` | System verification |
| `requirements.txt` | Python dependencies |
| `README.md` | Complete documentation |
| `EXPERIMENTS.md` | Results and recommendations |
| `IMPLEMENTATION_SUMMARY.md` | Technical summary |

---

## Key Points

✓ **Dataset**: 26-class EMNIST Letters, ~164 MB (fits on GitHub)
✓ **Best Model**: Wider architecture, 25 epochs, >94% accuracy
✓ **Training**: Reproducible with seed=42
✓ **Examples**: 3 synthetic handwritten letters (A, B, Z)
✓ **No External Downloads**: All data included in repo
✓ **No Kaggle API**: Not required
✓ **No Docker**: Pure Python + PyTorch
✓ **Fast Training**: 250-300 seconds on CPU

---

## For Questions

Refer to:
- `README.md` - Comprehensive project documentation
- `EXPERIMENTS.md` - Experiment results and analysis
- `IMPLEMENTATION_SUMMARY.md` - Technical implementation details
- Code comments - Implementation-specific notes

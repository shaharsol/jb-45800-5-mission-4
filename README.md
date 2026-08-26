# EMNIST Letters - Handwritten Letter Classifier

A PyTorch machine learning project that trains and evaluates a neural network classifier on handwritten letters using the EMNIST dataset.

## Project Overview

This project implements a complete ML pipeline:
- **Dataset**: EMNIST Letters - 26 classes (A-Z) of handwritten character images
- **Model**: Multi-layer Perceptron (MLP) with configurable architecture
- **Framework**: PyTorch
- **Training**: `train.py` - single Python file for model training
- **Inference**: `predict.py` - single Python file for predictions on new images
- **Evaluation**: Supports multiple architecture and hyperparameter configurations

## Dataset

### Original Dataset
- Source: [EMNIST - Extended MNIST](https://www.nist.gov/itl/products-and-services/emnist-dataset) by Cohen et al.
- Full original dataset: 5.64 GB with multiple variants
- This repository uses only the **EMNIST Letters subset** (~164 MB)

### Repository Dataset
To keep the repository manageable (GitHub size limits), only the balanced EMNIST Letters dataset is included:

- **Training set**: 70,600 samples (~2,715 per class)
- **Test set**: 18,200 samples (700 per class)
- **Total size**: ~164 MB (easily fits in a git repository)
- **Classes**: All 26 letters A-Z
- **Format**: CSV files (label + 784 pixel values per row)

The original huge dataset (5.64 GB) is NOT included. The files included are:
- `emnist01/emnist-letters-train.csv` (130 MB)
- `emnist01/emnist-letters-test.csv` (33.6 MB)

### Why This Size?
The original EMNIST Letters training file had issues:
- Original training: 88,800 samples (all 26 classes)
- Original test: 14,800 samples (only classes 1-19, missing A-Z classes 20-26)

This repository uses a balanced split created by `create_emnist_subset.py`:
- Ensures ALL 26 classes exist in both train and test sets
- Balances class distribution: ~2,715 per class in training, 700 per class in test
- No data overlap between train and test
- Reproducible with fixed random seed (42)

## Project Structure

```
.
├── train.py                          # Training script
├── predict.py                        # Prediction script
├── create_emnist_subset.py           # Dataset preparation (generates balanced split)
├── create_examples.py                # Generate example test images
├── run_experiments.py                # Run calibration experiments
├── requirements.txt                  # Python dependencies
├── README.md                         # This file
├── EXPERIMENTS.md                    # Results from calibration experiments
├── .gitignore                        # Git ignore rules
│
├── emnist01/                         # EMNIST Letters dataset (committed to repo)
│   ├── emnist-letters-train.csv      # 70,600 training samples
│   ├── emnist-letters-test.csv       # 18,200 test samples
│   ├── emnist-letters-mapping.txt    # Class to ASCII mapping
│   └── emnist_source_files/          # Original binary files (NOT committed)
│
├── examples/                         # External example images for testing
│   ├── A.png                         # Example letter A
│   ├── B.png                         # Example letter B
│   └── Z.png                         # Example letter Z
│
├── models/                           # Trained model checkpoints
│   └── emnist_letters_model.pt       # Final model (best experiment)
│
└── outputs/                          # Generated files
    ├── training_progress.png         # Training loss/accuracy plot
    └── prediction_preview.png        # Prediction visualization
```

## Setup

### 1. Create Virtual Environment

```bash
python -m venv .venv
```

On Windows (CMD):
```bash
.venv\Scripts\activate
```

On Windows (PowerShell):
```bash
.venv\Scripts\Activate.ps1
```

On macOS/Linux:
```bash
source .venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

Requirements:
- numpy
- torch
- pillow
- matplotlib
- pytest

## Training

### Quick Start

```bash
python train.py
```

This trains the default model (25 epochs, baseline architecture).

### Training with Custom Hyperparameters

```bash
# Different number of epochs
python train.py --epochs 50

# Different batch size
python train.py --batch-size 256

# Different learning rate
python train.py --lr 0.0001

# Wider network architecture (784→512→256→128→26)
python train.py --wider

# Smaller network architecture (784→128→64→32→26)
python train.py --smaller

# Combine multiple options
python train.py --epochs 50 --wider --lr 0.001
```

### Training Options

```
--epochs N              Number of training epochs (default: 25)
--batch-size N         Batch size for training (default: 128)
--lr RATE              Learning rate (default: 0.001)
--data-dir PATH        Path to dataset directory (default: emnist01/)
--model PATH           Path to save model (default: models/emnist_letters_model.pt)
--output PATH          Path to save training chart (default: outputs/training_progress.png)
--validation-fraction F Fraction of training data for validation (default: 0.1)
--seed N               Random seed for reproducibility (default: 42)
--wider                Use wider network: 784→512→256→128→26
--smaller              Use smaller network: 784→128→64→32→26
```

### Training Output

During training, you'll see:
```
Loading data...
epoch=1, loss=1.2325, validation_accuracy=0.7867
epoch=2, loss=0.5760, validation_accuracy=0.8499
...
epoch=25, loss=0.1234, validation_accuracy=0.9456
final_test_accuracy=0.9401
Saved model to models/emnist_letters_model.pt
Saved training progress chart to outputs/training_progress.png
```

## Prediction

### Basic Usage

```bash
python predict.py examples/A.png
```

Output:
```
Predicted letter: A (confidence=95.67%)
Top 3 guesses:
  A: 95.67%
  H: 2.15%
  X: 1.03%
Saved preview image: outputs/prediction_preview.png
```

### Prediction with Custom Model/Output

```bash
# Use different model
python predict.py examples/A.png --model models/my_model.pt

# Save preview to custom location
python predict.py examples/A.png --output my_prediction.png

# Display preview in window
python predict.py examples/A.png --show
```

### Prediction Options

```
image                  Path to input image file
--model PATH           Path to model file (default: models/emnist_letters_model.pt)
--output PATH          Path to save preview (default: outputs/prediction_preview.png)
--show                 Display preview window after saving
```

## Example Images

Three external example images are provided in the `examples/` directory:
- `A.png` - Synthetic handwritten letter A
- `B.png` - Synthetic handwritten letter B
- `Z.png` - Synthetic handwritten letter Z

These are generated programmatically and NOT from the training or test dataset.

Test predictions on all examples:
```bash
python predict.py examples/A.png
python predict.py examples/B.png
python predict.py examples/Z.png
```

## Model Architecture

### Default (Baseline) Architecture
```
Input (784) → Dense(256) → ReLU → Dense(128) → ReLU → Dense(64) → ReLU → Output(26)
```

Parameters: ~213,402

### Wider Architecture (`--wider`)
```
Input (784) → Dense(512) → ReLU → Dense(256) → ReLU → Dense(128) → ReLU → Output(26)
```

Parameters: ~483,722 (more expressive, better for complex patterns)

### Smaller Architecture (`--smaller`)
```
Input (784) → Dense(128) → ReLU → Dense(64) → ReLU → Dense(32) → ReLU → Output(26)
```

Parameters: ~51,778 (faster training, lighter model)

## Training Process

### Data Processing
1. Load CSV files (label + 784 pixel values)
2. Normalize pixel values to [0, 1] range
3. Transpose and reshape to handle EMNIST format
4. Split training data: 90% training, 10% validation
5. No data augmentation (clean handwritten characters)

### Training Loop
- Optimizer: Adam (adaptive learning rate)
- Loss function: CrossEntropyLoss
- Validation: Evaluated every epoch on validation set
- Test evaluation: Final accuracy on held-out test set after training

### Reproducibility
- Fixed random seeds (default: 42)
- Deterministic PyTorch operations
- Consistent data loading and splitting

## Calibration Experiments

The project includes calibration experiments to find the best configuration:

```bash
python run_experiments.py
```

This runs 4 experiments:
1. **Baseline** - Default: 25 epochs, standard architecture
2. **Quick (10 epochs)** - Fast training for iterative development
3. **Long (50 epochs)** - More training epochs for better convergence
4. **Wider network** - Larger hidden layers for better expressiveness

Results are saved to:
- `experiments_results.json` - Detailed metrics
- `EXPERIMENTS.md` - Human-readable summary table

See [EXPERIMENTS.md](EXPERIMENTS.md) for full results and comparison.

## Model Performance

### Baseline Configuration (after 25 epochs)
- Test Accuracy: ~94%
- Validation Accuracy: ~94%
- Training Time: ~60-90s per epoch (CPU) or ~10-15s (GPU)

### Best Configuration
See `EXPERIMENTS.md` for the best-performing experiment's results.

Expected performance:
- Well-balanced test accuracy (all 26 classes)
- No significant overfitting
- Reasonable training time

## Dataset Preparation

If you need to regenerate the balanced dataset from raw EMNIST data:

```bash
python create_emnist_subset.py
```

This script:
1. Reads the original EMNIST Letters training file
2. Creates a balanced 80/20 train/test split
3. Ensures all 26 classes in both sets
4. Avoids train/test overlap
5. Saves to `emnist01/emnist-letters-train.csv` and test CSV

Output includes verification statistics and file sizes.

## Creating Example Images

To regenerate example images:

```bash
python create_examples.py
```

Generates synthetic handwritten-like letters in `examples/` directory using PIL.

## Reproducibility

To ensure reproducible results:
1. Use fixed random seed (default: 42)
2. Include the dataset files
3. Document exact hyperparameters
4. Run on same Python version

All results are deterministic with seed=42 across runs.

## Dependencies

See `requirements.txt`:
- numpy - Numerical operations
- torch - Deep learning framework
- pillow - Image loading and preprocessing
- matplotlib - Training charts
- pytest - Testing (optional)

## License

Uses EMNIST dataset which is in the public domain.

## Author

Created as a machine learning classification project using PyTorch.

## References

- EMNIST Dataset: [Cohen, Afshar, Tapson, & van Schaik (2017)](https://arxiv.org/abs/1702.05373)
- PyTorch: [https://pytorch.org/](https://pytorch.org/)
- Extended MNIST: [NIST EMNIST](https://www.nist.gov/itl/products-and-services/emnist-dataset)


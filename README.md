# Handwritten Letter Classifier

PyTorch project that trains an MLP on the **EMNIST Letters** dataset to recognize handwritten letters.

This final test was completed by Zohar Peretz on August 2026.

## Files

- `train.py` — trains and evaluates the model
- `predict.py` — predicts a letter from an image
- `emnist01/` — EMNIST Letters dataset
- `public/` — handwritten sample images created in **Microsoft Paint**
- `models/` — saved trained models
- `outputs/` — training charts and prediction previews

## Dataset

The project uses the EMNIST Letters dataset with **26 letter classes (A-Z)**.

- Training set: **39,000 images**
- Test set: **18,200 images**
- Training: **1,500 images per class**
- Test: **700 images per class**
- Image size: **28 × 28 pixels**

The dataset is stored locally in `emnist01/`.

## Model

The classifier is a fully connected **Multi-Layer Perceptron (MLP)** implemented with PyTorch.

```text
784 → 256 → 128 → 64 → 26
```

## Usage

### Setup

```bash
python -m venv .venv
source .venv/Scripts/activate
python -m pip install -r requirements.txt
```

### Train

```bash
python train.py
```

Default: **25 epochs**.

Quick test:

```bash
python train.py --epochs 1 --batch-size 512
```

### Predict

```bash
python predict.py public/i-letter-2.png
```

The script predicts the letter, shows its confidence and top 3 guesses, and saves a preview.

## Dataset Credit

Uses the **EMNIST** dataset by Gregory Cohen, Saeed Afshar, Jonathan Tapson, and André van Schaik.

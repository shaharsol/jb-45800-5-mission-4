# Heart disease prediction

A small PyTorch neural network that predicts whether a patient has heart disease from 11 clinical
measurements. Train it with `train.py`, then score unseen patients with `predict.py`.

## Dataset

[Heart Failure Prediction Dataset](https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction)
(`fedesoriano/heart-failure-prediction`) from Kaggle: 918 patients, 11 features, binary target
`HeartDisease` (508 positive / 410 negative). It is a combination of five older UCI heart disease
datasets, deduplicated.

The CSV is committed at `data/heart.csv` (36 KB), so training works from a fresh clone with no
download and no Kaggle credentials.

| Feature | Meaning |
|---|---|
| `Age` | years |
| `Sex` | `M` / `F` |
| `ChestPainType` | `TA` typical angina, `ATA` atypical angina, `NAP` non-anginal pain, `ASY` asymptomatic |
| `RestingBP` | resting blood pressure, mm Hg |
| `Cholesterol` | serum cholesterol, mm/dl (`0` means not measured) |
| `FastingBS` | `1` if fasting blood sugar > 120 mg/dl, else `0` |
| `RestingECG` | `Normal`, `ST` (ST-T abnormality), `LVH` (left ventricular hypertrophy) |
| `MaxHR` | maximum heart rate achieved |
| `ExerciseAngina` | `Y` / `N` |
| `Oldpeak` | ST depression |
| `ST_Slope` | `Up`, `Flat`, `Down` |

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On a CPU-only machine, installing the smaller PyTorch build is worthwhile:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

## Usage

```bash
python train.py      # ~20 s on CPU, writes artifacts/model.pt and artifacts/metrics.json
python predict.py    # scores the five built-in unseen patients
```

`train.py` trains one model per seed (seeds 0-4 by default), reports the mean and standard deviation
of the metrics, and saves the model from the seed with the highest validation ROC AUC. Everything
`predict.py` needs, including the preprocessing statistics and the decision threshold, is stored
inside `artifacts/model.pt`.

Useful flags:

```bash
python train.py --hidden 128,64 --dropout 0.3 --epochs 200 --patience 30
python train.py --seeds 42                       # single run
python predict.py --json examples/patients.json  # score your own patients
python predict.py --threshold 0.35               # override the stored threshold
python predict.py --list-fields                  # show expected fields and allowed values
```

## What `train.py` does

1. **Treats zeros as missing.** 172 patients have `Cholesterol = 0` and one has `RestingBP = 0`;
   these are unmeasured values, not real readings. Each is replaced with the median of the observed
   values and flagged with an extra binary `*_missing` feature, so the model can tell an imputed
   value from a real one.
2. **Splits 70/15/15** into train/validation/test, stratified on the target.
3. **Preprocesses using training-split statistics only** — medians for imputation, mean and standard
   deviation for scaling the five continuous features, one-hot encoding for the five categorical
   ones. Pinned category levels keep the 22-column feature layout identical between training and
   prediction. No validation or test information leaks into the fitted statistics.
4. **Trains an MLP** (`22 -> 64 -> 32 -> 1`, ReLU, dropout 0.4) with Adam, `BCEWithLogitsLoss`, and
   early stopping on validation ROC AUC, keeping the best-validation weights.
5. **Tunes the decision threshold** on the validation set to maximise F1, instead of assuming 0.5.
6. **Reports** accuracy, precision, recall, F1, ROC AUC, and the confusion matrix on the held-out
   test set.

## Results

Tuned configuration, averaged over 5 seeds (each seed uses a different split):

| Metric | Validation | Test |
|---|---|---|
| ROC AUC | 0.9375 ± 0.0160 | 0.9252 ± 0.0374 |
| Accuracy | — | 0.8609 ± 0.0207 |
| F1 | — | 0.8768 ± 0.0130 |

The saved model (best validation seed) scores 0.930 ROC AUC, 0.855 accuracy and 0.865 F1 on its
held-out test split, with a confusion matrix of TN=54, FP=8, FN=12, TP=64 over 138 test patients.

See [EXPERIMENTS.md](EXPERIMENTS.md) for the eight configurations that were compared, what each one
changed, and why this one was chosen.

## Unseen input examples

`predict.py` ships with five hand-written patients that do not appear anywhere in `data/heart.csv`
(verified by an exact match check on all 11 feature columns). Output from the committed model:

| Unseen patient | Probability | Prediction | Expected |
|---|---|---|---|
| 39yo woman, atypical angina, healthy vitals, upsloping ST | 0.000 | no heart disease | no heart disease |
| 62yo man, asymptomatic, high fasting sugar, exercise angina, flat ST | 0.999 | heart disease | heart disease |
| 55yo man, non-anginal pain, mid-range vitals, flat ST | 0.548 | heart disease | borderline |
| 45yo woman, typical angina, hypertrophy, good exercise capacity | 0.002 | no heart disease | no heart disease |
| 68yo man, asymptomatic, high cholesterol, deep ST depression, downsloping ST | 0.997 | heart disease | heart disease |

The deliberately ambiguous third case lands near the threshold (0.548 against a threshold of 0.490)
rather than being confidently wrong, which is the behaviour you want from a calibrated model.

Three more examples live in `examples/patients.json` for the `--json` path. To score your own
patients, pass a JSON object or a list of objects with the 11 feature fields and an optional
`description`:

```json
[
  {
    "description": "60yo man, asymptomatic, flat ST",
    "Age": 60, "Sex": "M", "ChestPainType": "ASY", "RestingBP": 140,
    "Cholesterol": 230, "FastingBS": 0, "RestingECG": "Normal", "MaxHR": 130,
    "ExerciseAngina": "Y", "Oldpeak": 1.5, "ST_Slope": "Flat"
  }
]
```

## Repository layout

```
data/heart.csv            the Kaggle dataset, committed so training needs no download
train.py                  preprocessing, training, evaluation, saves artifacts/
predict.py                loads artifacts/, scores unseen patients
examples/patients.json    extra unseen inputs for `predict.py --json`
EXPERIMENTS.md            tuning log: every configuration tried and its metrics
requirements.txt          numpy, pandas, scikit-learn, torch
```

`artifacts/` is generated by `train.py` and is not committed.

This is a course exercise, not a medical device.

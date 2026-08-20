"""Run the trained heart-disease model on unseen patients.

Usage:
    python predict.py                     # score the five built-in unseen examples
    python predict.py --json my_patients.json
    python predict.py --list-fields       # show the expected input fields and allowed values

Requires artifacts/model.pt, produced by train.py.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

# Hand-written patients that are not present in data/heart.csv, so every one of
# them is genuinely unseen input for the model.
EXAMPLES = [
    {
        "description": "39yo woman, atypical angina, healthy vitals, upsloping ST",
        "expectation": "expected: no heart disease",
        "patient": {
            "Age": 39,
            "Sex": "F",
            "ChestPainType": "ATA",
            "RestingBP": 120,
            "Cholesterol": 190,
            "FastingBS": 0,
            "RestingECG": "Normal",
            "MaxHR": 175,
            "ExerciseAngina": "N",
            "Oldpeak": 0.0,
            "ST_Slope": "Up",
        },
    },
    {
        "description": "62yo man, asymptomatic, diabetic range fasting sugar, exercise angina, flat ST",
        "expectation": "expected: heart disease",
        "patient": {
            "Age": 62,
            "Sex": "M",
            "ChestPainType": "ASY",
            "RestingBP": 150,
            "Cholesterol": 0,  # 0 encodes "cholesterol not measured" in this dataset
            "FastingBS": 1,
            "RestingECG": "ST",
            "MaxHR": 105,
            "ExerciseAngina": "Y",
            "Oldpeak": 2.4,
            "ST_Slope": "Flat",
        },
    },
    {
        "description": "55yo man, non-anginal pain, mid-range vitals, flat ST",
        "expectation": "expected: borderline, leaning towards heart disease",
        "patient": {
            "Age": 55,
            "Sex": "M",
            "ChestPainType": "NAP",
            "RestingBP": 132,
            "Cholesterol": 240,
            "FastingBS": 0,
            "RestingECG": "Normal",
            "MaxHR": 145,
            "ExerciseAngina": "N",
            "Oldpeak": 0.8,
            "ST_Slope": "Flat",
        },
    },
    {
        "description": "45yo woman, typical angina, left ventricular hypertrophy, good exercise capacity",
        "expectation": "expected: no heart disease",
        "patient": {
            "Age": 45,
            "Sex": "F",
            "ChestPainType": "TA",
            "RestingBP": 118,
            "Cholesterol": 210,
            "FastingBS": 0,
            "RestingECG": "LVH",
            "MaxHR": 160,
            "ExerciseAngina": "N",
            "Oldpeak": 0.4,
            "ST_Slope": "Up",
        },
    },
    {
        "description": "68yo man, asymptomatic, high cholesterol, deep ST depression, downsloping ST",
        "expectation": "expected: heart disease, high confidence",
        "patient": {
            "Age": 68,
            "Sex": "M",
            "ChestPainType": "ASY",
            "RestingBP": 160,
            "Cholesterol": 320,
            "FastingBS": 1,
            "RestingECG": "LVH",
            "MaxHR": 95,
            "ExerciseAngina": "Y",
            "Oldpeak": 3.6,
            "ST_Slope": "Down",
        },
    },
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", type=Path, default=Path("artifacts/model.pt"))
    p.add_argument("--json", type=Path, help="JSON file with one patient object or a list of them")
    p.add_argument("--threshold", type=float, help="override the threshold stored with the model")
    p.add_argument("--list-fields", action="store_true", help="print expected fields and exit")
    return p.parse_args()


def build_model(input_dim: int, hidden: list[int], dropout: float) -> nn.Module:
    layers: list[nn.Module] = []
    prev = input_dim
    for width in hidden:
        layers.append(nn.Linear(prev, width))
        layers.append(nn.ReLU())
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        prev = width
    layers.append(nn.Linear(prev, 1))
    return nn.Sequential(*layers)


def load_bundle(path: Path) -> dict:
    if not path.exists():
        raise SystemExit(f"No trained model at {path}. Run `python train.py` first.")
    bundle = torch.load(path, map_location="cpu", weights_only=False)
    model = build_model(len(bundle["feature_names"]), bundle["config"]["hidden"], bundle["config"]["dropout"])
    model.load_state_dict(bundle["state_dict"])
    model.eval()
    bundle["model"] = model
    return bundle


def required_fields(prep: dict) -> list[str]:
    return list(prep["numeric_cols"]) + list(prep["binary_cols"]) + list(prep["categorical_levels"])


def encode(patient: dict, prep: dict) -> np.ndarray:
    """Turn one patient dict into the exact feature vector layout train.py used."""
    missing = [f for f in required_fields(prep) if f not in patient]
    if missing:
        raise SystemExit(f"Patient is missing field(s): {missing}")

    values = {}
    for col in prep["numeric_cols"] + prep["binary_cols"]:
        try:
            values[col] = float(patient[col])
        except (TypeError, ValueError):
            raise SystemExit(f"Field {col} must be numeric, got {patient[col]!r}")

    flags = []
    for col in prep["zero_as_missing"]:
        is_missing = values[col] <= 0
        flags.append(1.0 if is_missing else 0.0)
        if is_missing:
            values[col] = prep["medians"][col]

    numeric = [(values[col] - prep["means"][col]) / prep["stds"][col] for col in prep["numeric_cols"]]
    binary = [values[col] for col in prep["binary_cols"]]

    onehot = []
    for col, levels in prep["categorical_levels"].items():
        value = str(patient[col])
        if value not in levels:
            raise SystemExit(f"Field {col} must be one of {levels}, got {value!r}")
        onehot += [1.0 if value == level else 0.0 for level in levels]

    return np.asarray(numeric + flags + binary + onehot, dtype=np.float32)


def read_patients(path: Path) -> list[dict]:
    data = json.loads(path.read_text())
    records = data if isinstance(data, list) else [data]
    return [
        {
            "description": r.pop("description", f"patient {i + 1} from {path.name}"),
            "expectation": r.pop("expectation", ""),
            "patient": r.get("patient", r),
        }
        for i, r in enumerate(records)
    ]


def print_fields(prep: dict) -> None:
    print("Expected input fields:")
    for col in prep["numeric_cols"]:
        print(f"  {col:<15} numeric")
    for col in prep["binary_cols"]:
        print(f"  {col:<15} 0 or 1")
    for col, levels in prep["categorical_levels"].items():
        print(f"  {col:<15} one of {levels}")
    print(f"\nA value of 0 in {prep['zero_as_missing']} is treated as 'not measured'.")


def main() -> None:
    args = parse_args()
    bundle = load_bundle(args.model)
    prep = bundle["preprocessing"]

    if args.list_fields:
        print_fields(prep)
        return

    threshold = args.threshold if args.threshold is not None else float(bundle["threshold"])
    cases = read_patients(args.json) if args.json else EXAMPLES

    cfg = bundle["config"]
    test = bundle["metrics"]["test"]
    print(f"Model: {args.model}  trained_at={bundle['trained_at']}")
    print(f"  architecture {' -> '.join(str(h) for h in ['input'] + cfg['hidden'] + [1])}, dropout={cfg['dropout']}")
    print(f"  held-out test set: accuracy={test['accuracy']:.3f} roc_auc={test['roc_auc']:.3f} f1={test['f1']:.3f}")
    print(f"  decision threshold: {threshold:.3f}")
    print(f"\nScoring {len(cases)} unseen patient(s)\n" + "-" * 78)

    features = np.stack([encode(case["patient"], prep) for case in cases])
    with torch.no_grad():
        proba = torch.sigmoid(bundle["model"](torch.from_numpy(features)).squeeze(1)).numpy()

    for case, p in zip(cases, proba):
        verdict = "HEART DISEASE" if p >= threshold else "NO heart disease"
        print(f"{case['description']}")
        if case["expectation"]:
            print(f"  {case['expectation']}")
        print(f"  probability of heart disease: {p:.3f}  ->  prediction: {verdict}")
        print("-" * 78)


if __name__ == "__main__":
    main()

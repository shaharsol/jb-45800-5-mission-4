"""Train a small MLP to predict heart disease from the Kaggle Heart Failure Prediction dataset.

Usage:
    python train.py                       # train with the tuned configuration (see EXPERIMENTS.md)
    python train.py --hidden 128,64 --epochs 300 --dropout 0.3
    python train.py --seeds 42            # single run instead of the 5-seed default

Writes artifacts/model.pt (weights + preprocessing metadata) and artifacts/metrics.json.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from torch import nn

TARGET = "HeartDisease"
NUMERIC_COLS = ["Age", "RestingBP", "Cholesterol", "MaxHR", "Oldpeak"]
BINARY_COLS = ["FastingBS"]
# Levels are pinned so that the feature order never depends on what happens to
# appear in a given split.
CATEGORICAL_LEVELS = {
    "Sex": ["F", "M"],
    "ChestPainType": ["ASY", "ATA", "NAP", "TA"],
    "RestingECG": ["LVH", "Normal", "ST"],
    "ExerciseAngina": ["N", "Y"],
    "ST_Slope": ["Down", "Flat", "Up"],
}
# A zero in these columns means "not measured", not an actual measurement of 0.
ZERO_AS_MISSING = ["RestingBP", "Cholesterol"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=Path("data/heart.csv"))
    p.add_argument("--out", type=Path, default=Path("artifacts"))
    p.add_argument("--hidden", type=str, default="64,32", help="comma separated hidden layer widths")
    p.add_argument("--dropout", type=float, default=0.4)
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-3)
    p.add_argument("--patience", type=int, default=40, help="early stopping patience, 0 disables it")
    p.add_argument(
        "--restore-best",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="keep the weights from the best validation epoch instead of the last epoch",
    )
    p.add_argument("--seeds", type=str, default="0,1,2,3,4", help="comma separated seeds; metrics are averaged")
    p.add_argument("--tag", type=str, default="strong-regularization", help="label stored in metrics.json")
    return p.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_frame(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise SystemExit(f"Dataset not found at {path}. It ships with this repository.")
    df = pd.read_csv(path)
    missing = ({TARGET} | set(NUMERIC_COLS) | set(BINARY_COLS) | set(CATEGORICAL_LEVELS)) - set(df.columns)
    if missing:
        raise SystemExit(f"Dataset is missing expected columns: {sorted(missing)}")
    return df


def fit_preprocessor(train_df: pd.DataFrame) -> dict:
    """Learn imputation medians and standardisation statistics from the training split only."""
    medians = {}
    frame = train_df.copy()
    for col in ZERO_AS_MISSING:
        frame[col] = frame[col].astype("float64")
        observed = frame.loc[frame[col] > 0, col]
        medians[col] = float(observed.median())
        frame.loc[frame[col] <= 0, col] = medians[col]

    means = {col: float(frame[col].mean()) for col in NUMERIC_COLS}
    stds = {col: float(frame[col].std(ddof=0)) or 1.0 for col in NUMERIC_COLS}
    return {
        "numeric_cols": NUMERIC_COLS,
        "binary_cols": BINARY_COLS,
        "categorical_levels": CATEGORICAL_LEVELS,
        "zero_as_missing": ZERO_AS_MISSING,
        "medians": medians,
        "means": means,
        "stds": stds,
    }


def feature_names(prep: dict) -> list[str]:
    names = list(prep["numeric_cols"])
    names += [f"{col}_missing" for col in prep["zero_as_missing"]]
    names += list(prep["binary_cols"])
    for col, levels in prep["categorical_levels"].items():
        names += [f"{col}={level}" for level in levels]
    return names


def transform(df: pd.DataFrame, prep: dict) -> np.ndarray:
    blocks = []
    frame = df.copy()

    missing_flags = np.column_stack(
        [(frame[col] <= 0).to_numpy(dtype=np.float32) for col in prep["zero_as_missing"]]
    )
    for col in prep["zero_as_missing"]:
        frame[col] = frame[col].astype("float64")
        frame.loc[frame[col] <= 0, col] = prep["medians"][col]

    blocks.append(
        np.column_stack(
            [
                (frame[col].to_numpy(dtype=np.float32) - prep["means"][col]) / prep["stds"][col]
                for col in prep["numeric_cols"]
            ]
        )
    )
    blocks.append(missing_flags)
    blocks.append(np.column_stack([frame[col].to_numpy(dtype=np.float32) for col in prep["binary_cols"]]))

    for col, levels in prep["categorical_levels"].items():
        values = frame[col].astype(str).to_numpy()
        unknown = ~np.isin(values, levels)
        if unknown.any():
            raise SystemExit(f"Unknown value(s) {sorted(set(values[unknown]))} in column {col}")
        blocks.append(np.column_stack([(values == level).astype(np.float32) for level in levels]))

    return np.concatenate(blocks, axis=1).astype(np.float32)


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


@torch.no_grad()
def predict_proba(model: nn.Module, X: np.ndarray) -> np.ndarray:
    model.eval()
    logits = model(torch.from_numpy(X)).squeeze(1)
    return torch.sigmoid(logits).numpy()


def score(y_true: np.ndarray, proba: np.ndarray, threshold: float) -> dict:
    y_pred = (proba >= threshold).astype(int)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


def best_threshold(y_true: np.ndarray, proba: np.ndarray) -> float:
    grid = np.linspace(0.2, 0.8, 61)
    scores = [f1_score(y_true, (proba >= t).astype(int), zero_division=0) for t in grid]
    return float(grid[int(np.argmax(scores))])


def train_once(args: argparse.Namespace, df: pd.DataFrame, hidden: list[int], seed: int) -> dict:
    set_seed(seed)

    y = df[TARGET].to_numpy(dtype=np.int64)
    train_df, holdout_df, y_train, y_holdout = train_test_split(
        df, y, test_size=0.30, stratify=y, random_state=seed
    )
    val_df, test_df, y_val, y_test = train_test_split(
        holdout_df, y_holdout, test_size=0.50, stratify=y_holdout, random_state=seed
    )

    prep = fit_preprocessor(train_df)
    X_train, X_val, X_test = (transform(d, prep) for d in (train_df, val_df, test_df))

    model = build_model(X_train.shape[1], hidden, args.dropout)
    optimiser = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = nn.BCEWithLogitsLoss()

    X_train_t = torch.from_numpy(X_train)
    y_train_t = torch.from_numpy(y_train.astype(np.float32))

    best_auc, best_state, best_epoch, stale = -1.0, None, 0, 0
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(len(X_train_t))
        epoch_loss = 0.0
        for start in range(0, len(order), args.batch_size):
            batch = order[start : start + args.batch_size]
            optimiser.zero_grad()
            logits = model(X_train_t[batch]).squeeze(1)
            loss = loss_fn(logits, y_train_t[batch])
            loss.backward()
            optimiser.step()
            epoch_loss += loss.item() * len(batch)

        val_proba = predict_proba(model, X_val)
        val_auc = float(roc_auc_score(y_val, val_proba))
        history.append({"epoch": epoch, "train_loss": epoch_loss / len(order), "val_roc_auc": val_auc})

        if val_auc > best_auc:
            best_auc, best_epoch, stale = val_auc, epoch, 0
            if args.restore_best:
                best_state = copy.deepcopy(model.state_dict())
        else:
            stale += 1
            if args.patience and stale >= args.patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    val_proba = predict_proba(model, X_val)
    threshold = best_threshold(y_val, val_proba)
    return {
        "seed": seed,
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "threshold": threshold,
        "val": score(y_val, val_proba, threshold),
        "test": score(y_test, predict_proba(model, X_test), threshold),
        "model": model,
        "prep": prep,
        "split_sizes": {"train": len(train_df), "val": len(val_df), "test": len(test_df)},
    }


def summarise(runs: list[dict]) -> dict:
    out = {}
    for split in ("val", "test"):
        for metric in ("accuracy", "precision", "recall", "f1", "roc_auc"):
            values = [r[split][metric] for r in runs]
            out[f"{split}_{metric}_mean"] = float(np.mean(values))
            out[f"{split}_{metric}_std"] = float(np.std(values))
    return out


def main() -> None:
    args = parse_args()
    hidden = [int(x) for x in args.hidden.split(",") if x.strip()]
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]

    df = load_frame(args.data)
    print(f"Dataset: {args.data}  rows={len(df)}  positives={int(df[TARGET].sum())}")
    print(f"Architecture: {' -> '.join(str(h) for h in ['input'] + hidden + [1])}  dropout={args.dropout}")
    print(f"Max epochs={args.epochs}  lr={args.lr}  weight_decay={args.weight_decay}  patience={args.patience}")
    print(f"Weights kept: {'best validation epoch' if args.restore_best else 'last epoch'}")
    print()

    runs = []
    for seed in seeds:
        run = train_once(args, df, hidden, seed)
        runs.append(run)
        print(
            f"seed {seed:>3}  best_epoch={run['best_epoch']:>3}/{run['epochs_run']:<3}"
            f"  val_auc={run['val']['roc_auc']:.4f}  val_acc={run['val']['accuracy']:.4f}"
            f"  test_auc={run['test']['roc_auc']:.4f}  test_acc={run['test']['accuracy']:.4f}"
        )

    stats = summarise(runs)
    best = max(runs, key=lambda r: r["val"]["roc_auc"])

    print()
    print(f"Averaged over {len(seeds)} seed(s)")
    print(f"  val  roc_auc {stats['val_roc_auc_mean']:.4f} +/- {stats['val_roc_auc_std']:.4f}")
    print(f"  test roc_auc {stats['test_roc_auc_mean']:.4f} +/- {stats['test_roc_auc_std']:.4f}")
    print(f"  test accuracy {stats['test_accuracy_mean']:.4f} +/- {stats['test_accuracy_std']:.4f}")
    print(f"  test f1       {stats['test_f1_mean']:.4f} +/- {stats['test_f1_std']:.4f}")
    print()
    print(f"Saved model comes from seed {best['seed']} (highest validation ROC AUC)")
    tn, fp, fn, tp = (v for row in best["test"]["confusion_matrix"] for v in row)
    print(f"  test confusion matrix: TN={tn} FP={fp} FN={fn} TP={tp}")
    print(f"  decision threshold tuned on validation: {best['threshold']:.3f}")

    args.out.mkdir(parents=True, exist_ok=True)
    payload = {
        "state_dict": best["model"].state_dict(),
        "config": {
            "hidden": hidden,
            "dropout": args.dropout,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "batch_size": args.batch_size,
            "max_epochs": args.epochs,
            "patience": args.patience,
            "restore_best": args.restore_best,
            "best_epoch": best["best_epoch"],
            "seed": best["seed"],
        },
        "preprocessing": best["prep"],
        "feature_names": feature_names(best["prep"]),
        "threshold": best["threshold"],
        "metrics": {"val": best["val"], "test": best["test"]},
        "target": TARGET,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    torch.save(payload, args.out / "model.pt")

    (args.out / "metrics.json").write_text(
        json.dumps(
            {
                "tag": args.tag,
                "hidden": hidden,
                "dropout": args.dropout,
                "lr": args.lr,
                "weight_decay": args.weight_decay,
                "max_epochs": args.epochs,
                "patience": args.patience,
                "restore_best": args.restore_best,
                "seeds": seeds,
                "split_sizes": best["split_sizes"],
                "per_seed": [
                    {k: r[k] for k in ("seed", "best_epoch", "epochs_run", "threshold", "val", "test")}
                    for r in runs
                ],
                "summary": stats,
                "saved_model": {"seed": best["seed"], "val": best["val"], "test": best["test"]},
            },
            indent=2,
        )
        + "\n"
    )
    print(f"\nWrote {args.out / 'model.pt'} and {args.out / 'metrics.json'}")


if __name__ == "__main__":
    main()

# Tuning log

All configurations trained by `train.py` on `data/heart.csv`, differing only in the hyperparameters
listed. Each row is the mean over 5 seeds (0-4), one stratified 70/15/15 split per seed. Selection
metric: validation ROC AUC.

## Round 1: architecture and epoch budget

| # | Branch | Hidden layers | Max epochs | Early stop | Dropout | Weight decay | Val ROC AUC | Test ROC AUC | Test acc | Test F1 |
|---|---|---|---|---|---|---|---|---|---|---|
| A | `exp/baseline` | 32 | 50 | none, keep last epoch | 0.0 | 0 | 0.9298 ± 0.0177 | 0.9266 ± 0.0287 | 0.8623 | 0.8808 |
| B | `exp/baseline` | 32 | 50 | none, keep best epoch | 0.0 | 0 | 0.9309 ± 0.0176 | 0.9265 ± 0.0281 | 0.8551 | 0.8729 |
| C | `exp/wide-shallow` | 128 | 300 | patience 40 | 0.2 | 1e-4 | 0.9343 ± 0.0171 | 0.9241 ± 0.0345 | 0.8652 | 0.8830 |
| D | `exp/two-layer-dropout` | 64, 32 | 300 | patience 40 | 0.2 | 1e-4 | 0.9355 ± 0.0166 | 0.9252 ± 0.0356 | 0.8551 | 0.8743 |
| E | `exp/deep-four-layer` | 128, 64, 32, 16 | 300 | patience 40 | 0.3 | 1e-4 | 0.9343 ± 0.0148 | 0.9229 ± 0.0334 | 0.8507 | 0.8688 |
| F | `exp/long-training` | 64, 32 | 500 | none, keep last epoch | 0.2 | 1e-4 | 0.9182 ± 0.0142 | 0.9042 ± 0.0347 | 0.8478 | 0.8660 |
| G | `exp/slow-lr` | 64, 32 | 500 | patience 60, lr 3e-4 | 0.2 | 1e-4 | 0.9340 ± 0.0170 | 0.9246 ± 0.0349 | 0.8565 | 0.8751 |
| H | `exp/strong-regularization` | 64, 32 | 300 | patience 40 | 0.4 | 1e-3 | **0.9375 ± 0.0160** | 0.9252 ± 0.0374 | 0.8609 | 0.8768 |

Best epoch observed across runs: 44-132 of the available budget.

## Round 2: finalists over 10 seeds (0-9)

| # | Configuration | Val ROC AUC | Test ROC AUC | Test acc | Test F1 |
|---|---|---|---|---|---|
| A | 32, 50 epochs, no regularisation | 0.9273 ± 0.0154 | 0.9256 ± 0.0214 | 0.8565 | 0.8752 |
| D | 64, 32, dropout 0.2, wd 1e-4 | 0.9341 ± 0.0162 | 0.9254 ± 0.0263 | 0.8558 | 0.8756 |
| H | 64, 32, dropout 0.4, wd 1e-3 | **0.9356 ± 0.0150** | 0.9257 ± 0.0278 | 0.8594 | 0.8771 |
| I | 64, 32, dropout 0.3, wd 5e-4 | 0.9346 ± 0.0155 | 0.9242 ± 0.0279 | 0.8551 | 0.8742 |
| J | 96, 48, dropout 0.4, wd 1e-3, batch 16 | 0.9322 ± 0.0137 | 0.9253 ± 0.0258 | 0.8609 | 0.8793 |

## Decision

`exp/strong-regularization` (H) merged into `main`: 64 -> 32 hidden units, dropout 0.4, weight decay
1e-3, Adam at lr 1e-3, batch size 32, up to 300 epochs, early stopping after 40 epochs without
validation improvement, best-validation weights.

## Reproducing a row

```bash
python train.py --seeds 0,1,2,3,4 --hidden 64,32 --dropout 0.4 --weight-decay 1e-3 \
                --epochs 300 --patience 40 --restore-best          # row H, the merged config
python train.py --seeds 0,1,2,3,4 --hidden 32 --dropout 0 --weight-decay 0 \
                --epochs 50 --patience 0 --no-restore-best         # row A, the baseline
python train.py --seeds 0,1,2,3,4 --hidden 64,32 --dropout 0.2 --weight-decay 1e-4 \
                --epochs 500 --patience 0 --no-restore-best        # row F
```

# jb-45800-5-mission-4

## Training

```bash
python3 train.py --data_dir "./archive"
```

### `--subset_fraction`

Use a stratified fraction of the dataset for experimentation, e.g. to see how less
training data affects accuracy:

```bash
python3 train.py --subset_fraction 0.1
```

This only *selects* a per-class random sample of images in memory for that run; it
does **not** delete, move, or modify anything on disk. The full dataset in `archive/`
is always left untouched, and omitting the flag (or using `--subset_fraction 1.0`)
trains on 100% of the data again.

## Prediction

The checkpoint to use is hardcoded in `predict.py` as `MODEL_PATH`
(currently `experiment_10pct_model.pt`) — there's no `--model` flag.

```bash
python3 predict.py --image "./predict-data/example1.png"
python3 predict.py --image_dir "./predict-data"
```

If neither `--image` nor `--image_dir` is given, `predict.py` defaults to reading
every image in `predict-data/`.

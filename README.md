# How to run

Run preprocessing to clean data and create a reproducible train/validation split:

```bash
python PreProcessing.py
```

Train and evaluate a model (`--save` saves it)<br>
See all options with `python Main.py --help`. 

```bash
python Main.py --model bert-base-uncased --save
```

Tune learning rate, batch size, weight decay and warmup ratio for one encoder with Optuna Hyperband (`--batch-size`, `--learning-rate`, `--weight-decay` and `--warmup-ratio` are then overridden by the tuned values). Trials use epochs as their budget and validation weighted F1 on `data/val.csv` for pruning and selection. The model is trained again with the selected learning rate and then evaluated on `data/dev.csv`.

```bash
python Main.py --model bert-base-uncased --epochs 10 --tune-trials 30 --save
```
With `--save`, a tuning run also writes a CSV in `tuning_runs/` with the learning rate, trial status, and validation weighted F1 per epoch.

For a quick test that the pipeline works, train on a small fixed subset of the training data with `--train-limit`
(the limit is recorded in `results.csv`, so test runs are not mistaken for real ones):

```bash
python Main.py --model bert-base-uncased --train-limit 20 --epochs 1 --num-seeds 2
```

Evaluate a saved model by result ID:

```bash
python Main.py --evaluate-saved 1
```

The model is evaluated and, with `--save`, exported.

Training results, settings, and metrics are saved in `results.csv`. Create plots by result ID:

```bash
python Visualization.py 1 loss
python Visualization.py 1 confusion-matrix
```

## Modules

- `PreProcessing.py`: cleans and splits the data.
- `DataHandler.py`: loads data and encodes labels.
- `EncoderTraining.py`: trains encoder models.
- `Evaluator.py`: evaluates models and records results.
- `Main.py`: connects the pipeline.
- `Visualization.py`: plots results.

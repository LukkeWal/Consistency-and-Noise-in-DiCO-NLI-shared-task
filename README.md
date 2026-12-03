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

## Directional consistency training

Run these three configurations with the same encoder, batch size, learning rate, and seed to compare standard fine-tuning, paired batching alone, and consistency training.

```bash
# Standard fine-tuning
python Main.py --model bert-base-uncased --batch-size 8 --save

# Paired control
python Main.py --model bert-base-uncased --batch-size 8 --pair-batches mixed --save

# Paired batches with a consistency loss
python Main.py --model bert-base-uncased --batch-size 8 --pair-batches mixed --consistency-weight 0.5 --save
```

`--pair-batches` keeps `(A, B)` and `(B, A)` in the same training batch when they share a source pair ID and their texts are reversed. Use a batch size of at least 2. Unpaired examples still contribute to the classification loss.

`--pair-batches mixed` spreads unpaired examples across batches with reverse pairs when space allows. Use `--pair-batches grouped` to reproduce the original layout. Passing `--pair-batches` without a value uses `mixed`. To compare the layouts, leave the consistency weight at zero and use the same seed and training settings.

The terminal shows validation weighted F1 and `NEGATIVE_OTHER` precision, recall, and F1 at the selected checkpoint. The `loss_history` field in `results.csv` includes those validation metrics for every label at every epoch.

`--consistency-weight` defaults to `0`. A positive weight requires `--pair-batches` and adds a penalty when predicted label probabilities disagree after swapping forward and backward entailment for the reversed input. The value `0.5` is an example. Checkpoint selection uses classification loss on `data/val.csv`. The model predicts each input order independently on `data/dev.csv`, where we report weighted F1, soft consistency, and hard consistency.

## Learning-rate tuning

Tune the learning rate for one encoder with Optuna Hyperband. Trials use epochs as their budget and validation loss on `data/val.csv` for pruning and selection. The model is trained again with the selected learning rate and then evaluated on `data/dev.csv`.

```bash
python Main.py --model bert-base-uncased --epochs 10 --tune-trials 30 --save
```
With `--save`, a tuning run also writes a CSV in `tuning_runs/` with the learning rate, trial status, and validation loss per epoch.
The CSV shares the result ID, model name, and seed of the saved model.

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

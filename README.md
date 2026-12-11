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

Each run prints loss and Jensen-Shannon divergence (JSD) per epoch and stores them in `loss_history`: `train_loss` is `train_ce` (cross-entropy) plus `train_weighted_jsd` (weight × JSD), `train_jsd` is the unweighted JSD per reverse pair, and `val_jsd` is the unweighted JSD of the validation reverse pairs. `val_loss` is cross-entropy only. Training JSD is only measured with `--pair-batches` (also at weight 0). The JSD values are for analysis, for example to choose the weight by hand.

Use `--consistency-mode percentage` to combine the losses as `(1 - weight) * cross-entropy + weight * JSD`; its weight must be between 0 and 1. The default `cumulative` mode uses `cross-entropy + weight * JSD`. The percentage formula applies to every training batch, including batches with no reverse pairs (whose JSD contribution is zero). Validation loss remains unweighted cross-entropy. For example:

```bash
python Main.py --model bert-base-uncased --batch-size 8 --pair-batches mixed --consistency-weight 0.5 --consistency-mode percentage --save
```

`--consistency-weight` defaults to `0`. A positive weight requires `--pair-batches` and adds a penalty when predicted label probabilities disagree after swapping forward and backward entailment for the reversed input. The value `0.5` is an example. Checkpoint selection uses weighted F1 on `data/val.csv`. The model predicts each input order independently on `data/dev.csv`, where we report weighted F1, soft consistency, and hard consistency.

### Past predictions as the consistency target (exploratory)

With `--consistency-target past`, the JSD term no longer compares the two current predictions of a reverse pair. Instead, each current prediction is compared with a running average (EMA) of its partner's predictions from earlier epochs, after swapping forward and backward entailment. The target is detached, so only the current prediction is pulled toward it. This is similar to temporal ensembling. During the first `--target-warmup-epochs` epochs (default 1), the normal current-pair JSD is used. `--ema-decay` (default 0.6) sets how much weight older epochs keep. The averages are bias-corrected, so early epochs are not pulled toward zero. Inference is unchanged. The logged `train_jsd` stays the JSD between the current predictions so runs remain comparable, while `train_weighted_jsd` is the weighted past-target term. This option requires a positive `--consistency-weight` and does not support `--decompose` yet.

```bash
python Main.py --model bert-base-uncased --batch-size 8 --pair-batches mixed --consistency-weight 1 --consistency-target past --save
```

## Hyperparameter tuning

Tune learning rate, batch size, weight decay and warmup ratio for one encoder with Optuna Hyperband. The tuned values override `--batch-size`, `--learning-rate`, `--weight-decay` and `--warmup-ratio`. Trials use epochs as their budget and validation loss on `data/val.csv` for pruning and selection; within each training run, checkpoint selection and early stopping use validation weighted F1. The model is trained again with the selected parameters and then evaluated on `data/dev.csv`.

```bash
python Main.py --model bert-base-uncased --epochs 10 --tune-trials 30 --save
```
To tune a model with paired batches and a consistency loss, add the same options to the tuning command:

```bash
python Main.py --model bert-base-uncased --epochs 10 --tune-trials 30 --pair-batches mixed --consistency-weight 0.5 --save
```

Hyperband tunes the four parameters listed above; the consistency weight and batch layout stay fixed for the run. With `--save`, a tuning run also writes a CSV in `tuning_runs/` with the trial parameters, status, and validation loss and JSD per epoch. The CSV shares the result ID, model name, and seed of the saved model.

For a quick test that the pipeline works, train on a small fixed subset of the training data with `--train-limit`
(the limit is recorded in `results.csv`, so test runs are not mistaken for real ones):

```bash
python Main.py --model bert-base-uncased --train-limit 20 --epochs 1 --num-seeds 2
```

The subset is selected by row, so a small limit can separate reverse pairs. A positive consistency weight requires at least one complete reverse pair in the selected subset.

Evaluate a saved model by result ID:

```bash
python Main.py --evaluate-saved 1
```

The model is evaluated and, with `--save`, exported.

Training results, settings, and metrics are saved in `results.csv`. The `loss-jsd` plot shows weighted training JSD, weighted training cross-entropy, total training loss, and validation loss (unweighted cross-entropy). Create plots by result ID:

```bash
python Visualization.py 1 loss
python Visualization.py 1 loss-jsd
python Visualization.py 1 confusion-matrix
```

## Modules

- `PreProcessing.py`: cleans and splits the data.
- `DataHandler.py`: loads data and encodes labels.
- `EncoderTraining.py`: trains encoder models.
- `Evaluator.py`: evaluates models and records results.
- `Main.py`: connects the pipeline.
- `Visualization.py`: plots results.

## Decomposed entailment

Use `--decompose` to train one binary classifier on both directions of each pair. The first direction asks whether text A follows from text B, and the second asks whether B follows from A. Their yes/no answers map respectively to backward entailment (yes/no), equivalence (yes/yes), forward entailment (no/yes), and negative/other (no/no). Binary cross-entropy is averaged across the two directions; validation F1 and development metrics use the reconstructed four labels.

```bash
python Main.py --model bert-base-uncased --decompose --save
python Main.py --model bert-base-uncased --decompose --pair-batches mixed --consistency-weight 0.5 --tune-trials 30 --epochs 10 --save
```

Decomposition also works with paired batching, consistency loss, Hyperband, and saved-model evaluation. For the consistency loss, the two binary probabilities are combined into a four-label distribution by multiplying the directional probabilities. With dropout during training, repeated predictions for reverse pairs can differ, so the penalty can encourage stability across those passes. At inference, reversed predictions are symmetric, but the official soft consistency score does not count negative/other predictions as consistent. Decomposition roughly doubles the encoder work per example.

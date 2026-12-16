# How to run

Run preprocessing to clean data and create a reproducible train/validation split:

```bash
python PreProcessing.py
```

By default, the training set contains 2,329 examples. Running python PreProcessing.py --reverse-negative adds the reversed version of each NEGATIVE_OTHER example, 
assuming that the label stays the same when swapping the inputs. This increases the training set to 2,700 examples. The validation and dev sets remain unchanged.

To switch back to the original training set, 
run python PreProcessing.py --no-reverse-negative or leave out the flag.

```bash
python PreProcessing.py --reverse-negative
python Main.py --model bert-base-uncased --pair-batches mixed --consistency-weight 1.2 --loss_function kld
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

`--pair-batches mixed` spreads unpaired examples across batches with reverse pairs when space allows. Use `--pair-batches grouped` to reproduce the original layout. Passing `--pair-batches` without a value uses `mixed`.

`--pair-batches stratified` groups reverse pairs by their two labels, regardless of order.
It shuffles each group and distributes the pairs across batches in turn.
Singles are grouped by label and fill the remaining slots. Each training row is
used once per epoch. Small batches may omit some labels.

This adapts [Zhao and Zhang (2014), section 3](https://arxiv.org/pdf/1405.3080)
to DiCo-NLI. We use label groups and preserve whole pairs. The paper also
describes clustering within classes and weighting samples by stratum.

```bash
python Main.py --model bert-base-uncased --batch-size 16 --pair-batches stratified --consistency-weight 1.2
```

The terminal shows validation weighted F1 and `NEGATIVE_OTHER` precision, recall, and F1 at the selected checkpoint. The `loss_history` field in `results.csv` includes those validation metrics for every label at every epoch.

With `--pair-batches`, the default `paired` mode adds the cross-entropy (CE) of both directions and a consistency penalty for each pair. The model swaps the forward and backward probabilities of the reversed example before comparing predictions. All complete pairs contribute, including reversed `NEGATIVE_OTHER` pairs. Singles contribute one CE term.

In paired mode the total is divided by the number of pairs plus singles. Even at zero weight, this can scale CE differently from the standard baseline.

Choose the penalty with `--loss_function`:
- `jsd` (default) uses Jensen-Shannon divergence.
- `kld` uses directional KL(P || Q) once per pair, following Equation (2) in *Striking a Balance*. P is the original prediction and Q is the label-aligned prediction for the flipped or generated reverse. Instance IDs determine the direction even when the batch is shuffled. Untagged pairs use source order.

Use a positive `--consistency-weight` to include the penalty in training. Tune it separately for each function because KL is unbounded.

There are two options for --consistency-schedule:
- fixed (default) keeps lambda constant throughout training.
- linear gradually increases lambda from zero to the specified weight during training. If training stops early, lambda might not reach its final value.
For example, to gradually increase lambda from 0 to 0.5:
```bash
python Main.py --model bert-base-uncased --pair-batches mixed --consistency-weight 0.5 --consistency-schedule linear
```
Training logs show `train_ce`, the raw mean penalty per pair (`train_jsd` or `train_kld`) and its weighted contribution (`train_weighted_jsd` or `train_weighted_kld`). Validation uses CE alone and always reports `val_jsd` for comparison across runs.

The previous loss functions are still available through --consistency-mode:
- cumulative calculates CE + weight * penalty, where CE and the penalty are averaged separately.
- percentage calculates (1 - weight) * CE + weight * penalty, where the weight must be between 0 and 1.

```bash
python Main.py --model bert-base-uncased --batch-size 8 --pair-batches mixed --consistency-weight 0.5 --consistency-mode percentage --save
```

`--consistency-weight` defaults to `0`. A positive weight requires `--pair-batches` and adds a penalty when predicted label probabilities disagree after swapping forward and backward entailment for the reversed input. The value `0.5` is an example. Checkpoint selection uses weighted F1 on `data/val.csv`. The model predicts each input order independently on `data/dev.csv`, where we report weighted F1, soft consistency, and hard consistency.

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

Training results, settings, and metrics are saved in `results.csv`. The `loss-components` plot shows the weighted training penalty, weighted training cross-entropy, total training loss, and validation loss (unweighted cross-entropy). Create plots by result ID:

```bash
python Visualization.py 1 loss
python Visualization.py 1 loss-components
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

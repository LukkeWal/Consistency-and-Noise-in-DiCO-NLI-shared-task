# How to run

Run preprocessing to clean data and create a reproducible train/validation split:

```bash
python PreProcessing.py
```

The cleaned training CSV may contain original and reversed rows. Training ignores rows marked
`__flipped` or `__reverse_negative` and generates a reverse for every retained original in each batch.
The optional preprocessing flag `--reverse-negative` therefore does not change the examples used in training.
Validation and dev data are not changed by this training behavior.

Train and evaluate a model (`--save` saves it)<br>
See all options with `python Main.py --help`. 

```bash
python Main.py --model bert-base-uncased --save
```

## Directional consistency training

Each training batch starts with original dataset examples. For every example `(A, B)`, training
creates `(B, A)` and swaps the forward and backward entailment labels; equivalence and
negative/other retain their labels. This also applies to examples with no reverse row in the CSV.
For negative/other, the generated label assumes it remains negative/other after reversal.

The training objective is the batch mean of
`CE(A, B) + CE(B, A) + weight * divergence(A, B)`. Before comparing predictions, the
forward and backward probabilities of the reversed example are swapped. `--batch-size` counts
original examples, so the encoder processes twice as many directions per training batch.
The maximum annealing weight defaults to 100 and may be set to 0 to train with only the two CE terms:

```bash
python Main.py --model bert-base-uncased --batch-size 8 --annealing-weight 0.5 --save
python Main.py --model bert-base-uncased --annealing-weight 0.5 --loss-function kld
```

`--loss-function jsd` selects Jensen-Shannon divergence (the default); `kld` selects
KL(original || aligned reverse). The two penalties have different scales.

The consistency weight ramps up with `--annealing-type linear` (default) or `gaussian`.
`--annealing-reference-epochs` is the baseline's best validation-F1 checkpoint epoch (default 3).
The ramp lasts `ceil(annealing_warmup_ratio * reference_epochs * ceil(N / batch_size))`
optimizer steps, where N is the number of retained original training examples. The ratio
`--annealing-warmup-ratio` defaults to 1 and must be between 0 and 1; at 0, the maximum
weight applies immediately. Linear starts at zero; Gaussian starts at `exp(-5)` times
its maximum. Step counting starts at zero, and the maximum applies from step T onward.
Gradient accumulation is fixed at 1. Annealing currently supports single-device training.
The learning-rate option `--warmup-ratio` is separate. During Hyperband, ramp steps are
recalculated for each trial's batch size. Results save the schedule settings, ramp duration,
and the average applied weight per epoch.

`--batch-type stratified` (the default) spreads examples by label across batches;
`--batch-type random` shuffles original examples into batches. The reverse of each example
is generated regardless of this option.

Training logs include CE and divergence components. Validation uses CE on the original validation
rows and reports JSD for reverse pairs present in that data. Checkpoint selection uses validation
weighted F1. Development evaluation uses the original development rows.

### Past predictions as the consistency target (optional)

With `--consistency-target past`, the consistency term no longer compares the two current predictions of a reverse pair. Each current prediction is compared with a running average (EMA) of its partner's predictions from earlier epochs, after swapping forward and backward entailment. The target is detached, so only the current prediction is pulled toward it. This follows temporal ensembling (Laine & Aila, 2017). With `--loss-function kld` the divergence is KL(past target || current prediction).

- `--ema-decay` (default 0.6) sets how much weight older epochs keep; the averages are bias-corrected.
- During the first `--target-warmup-epochs` (default 1), and for pairs without history yet, the normal current-pair divergence is used.
- The annealing weight and warmup apply to the past term exactly as to the normal term.
- The logged `train_jsd`/`train_kld` stays the current-pair divergence so runs remain comparable; `train_weighted_*` is the term actually used.
- The default `current` behaves exactly as before. `past` does not support `--decompose` yet.

```bash
python Main.py --model bert-base-uncased --annealing-weight 100 --annealing-reference-epochs 6 --consistency-target past --save
```

## Hyperparameter tuning

Tune learning rate, batch size, weight decay and warmup ratio for one encoder with Optuna Hyperband. The tuned values override `--batch-size`, `--learning-rate`, `--weight-decay` and `--warmup-ratio`. Trials use epochs as their budget and the best validation loss so far on `data/val.csv` for pruning and selection; within each training run, checkpoint selection and early stopping use validation weighted F1. The model is trained again with the selected parameters and then evaluated on `data/dev.csv`.

```bash
python Main.py --model bert-base-uncased --epochs 10 --tune-trials 30 --save
```
To tune a model with stratified batches and a consistency loss, add the same options to the tuning command:

```bash
python Main.py --model bert-base-uncased --epochs 10 --tune-trials 30 --batch-type stratified --annealing-weight 0.5 --save
```

Hyperband tunes the four parameters listed above; the annealing settings and batch type stay fixed for the run. With `--save`, a tuning run also writes a CSV in `tuning_runs/` with the trial parameters, status, and validation loss and JSD per epoch. The CSV shares the result ID, model name, and seed of the saved model.

For a quick test that the pipeline works, train on a small fixed subset of the training data with `--train-limit`
(the limit is recorded in `results.csv`, so test runs are not mistaken for real ones):

```bash
python Main.py --model bert-base-uncased --train-limit 20 --epochs 1 --num-seeds 2
```

The subset is selected from retained original rows before their reversals are generated.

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
python Main.py --model bert-base-uncased --decompose --batch-type random --annealing-weight 0.5 --tune-trials 30 --epochs 10 --save
```

Decomposition also works with stratified batching, consistency loss, Hyperband, and saved-model evaluation. For the consistency loss, the two binary probabilities are combined into a four-label distribution by multiplying the directional probabilities. With dropout during training, repeated predictions for reverse pairs can differ, so the penalty can encourage stability across those passes. At inference, reversed predictions are symmetric, but the official soft consistency score does not count negative/other predictions as consistent. Decomposition evaluates both binary directions for each generated input order.


## Running on Habrok
Run every command from the repository root, because the scripts use relative paths.
1. Ssh into Habrok and set up git access (token or SSH key).
2. Clone the repo on /scratch:
    - `cd /scratch/$USER`
    - `git clone git@github.com:LukkeWal/Consistency-and-Noise-in-DiCO-NLI-shared-task.git`
    - `cd Consistency-and-Noise-in-DiCO-NLI-shared-task`
3. Run the setup once (venv, organizers' scorer in `SemEval_source/`, preprocessing, model downloads):
    - `bash habrok/setup_env.sh`
4. Each line of a `habrok/setups_*.txt` file is one array task (the `Main.py` arguments). Lines starting with `#` are skipped.
    - `setups_pilot.txt`: 1 and 2 epochs per model, to measure time and memory.
    - `setups_baselines.txt`: the four baselines (Hyperband, 100 trials, 6 epochs, no consistency loss).
    - `setups_example.txt`: consistency runs; set `--annealing-reference-epochs` to each model's baseline best epoch first.
5. Run the pilot:
    - `sbatch --array=1-8 --time=00:30:00 habrok/run_array.sh habrok/setups_pilot.txt`
6. Wait until done (check with `squeue --me`).
7. Get `jobinfo <jobid>_<n>` for n = 1 to 8: wall time and maximum memory.
8. Final run:
    - `sbatch --array=1-<N>%<NUM_GPUS> --time=<T> --mem=<M> habrok/run_array.sh habrok/setups_baselines.txt`
    - `<N>`: number of setup lines, `grep -cv -e '^\s*#' -e '^\s*$' habrok/setups_baselines.txt`.
    - `<NUM_GPUS>`: maximum number of tasks (GPUs) at once. Affects fair-share priority on Habrok.
    - `<T>`/`<M>`: calculate from the pilot's jobinfo results.
9. Each task writes to its own `runs/<setups name>_<job>_<task>/`. Merge them:
    - `python merge_results.py runs/setups_baselines_*/results.csv --output results_baselines.csv`

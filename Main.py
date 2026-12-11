"""Command-line entry point for the DiCo-NLI pipeline."""
import argparse
import csv
from dataclasses import asdict, replace
import gc
import json
import math
import os
from pathlib import Path
import statistics

import numpy as np

# Select the PyTorch backend before importing Transformers through the pipeline modules.
os.environ.setdefault("USE_TF", "0")

from DataHandler import read_transform_dico
from EncoderTraining import MODEL_IDS, PAIR_BATCH_LAYOUTS, TrainingConfig, train_encoder
from Evaluator import append_result, evaluate, load_saved_model, print_report

# Run i (counting from 0) uses seed BASE_SEED + i.
BASE_SEED = 42
SUMMARY_METRICS = ("weighted_f1", "soft_cons", "hard_cons", "accuracy")

def print_seed_summary(runs):
    """Print per-seed metrics and mean ± sample standard deviation."""
    print(f"\nSummary over {len(runs)} seeds")
    print(f"{'id':>4} {'seed':>6} " + " ".join(f"{m:>11}" for m in SUMMARY_METRICS))
    for run in runs:
        print(f"{run['id']:>4} {run['seed']:>6} " + " ".join(f"{run[m]:>11.4f}" for m in SUMMARY_METRICS))
    for name, func in (("mean", statistics.mean), ("std", statistics.stdev)):
        print(f"{name:>11} " + " ".join(f"{func([run[m] for run in runs]):>11.4f}" for m in SUMMARY_METRICS))

def print_loss_history(loss_history, weight, mode):
    """Print loss next to JSD per epoch, to help choose the consistency weight by hand."""
    columns = ("train_loss", "train_ce", "train_weighted_ce", "train_jsd", "train_weighted_jsd", "val_loss", "val_jsd")
    print(f"\nLoss and JSD per epoch (mode {mode}, consistency weight {weight:g}; train_loss = train_weighted_ce + train_weighted_jsd)")
    print(f"{'epoch':>5} " + " ".join(f"{name:>18}" for name in columns))
    for row in loss_history:
        values = ("-" if row[name] is None else f"{row[name]:.4f}" for name in columns)
        print(f"{row['epoch']:>5g} " + " ".join(f"{value:>18}" for value in values))


TUNED_PARAMS = ("learning_rate", "batch_size", "weight_decay", "warmup_ratio")


def tune_hyperparameters(pairs, labels, val_pairs, val_labels, config, n_trials, *, pair_ids=None,
                         val_pair_ids=None):
    """Select hyperparameters with the lowest validation loss."""
    import optuna

    def objective(trial):
        trial_config = replace(
            config,
            learning_rate=trial.suggest_float("learning_rate", 1e-6, 1e-4, log=True),
            batch_size=trial.suggest_categorical("batch_size", [8, 16, 32]),
            weight_decay=trial.suggest_float("weight_decay", 1e-4, 1e-1, log=True),
            warmup_ratio=trial.suggest_float("warmup_ratio", 0.0, 0.1),
        )
        model, tokenizer, loss_history, _ = train_encoder(
            pairs, labels, val_pairs, val_labels, trial_config, trial=trial, pair_ids=pair_ids,
            val_pair_ids=val_pair_ids,
        )
        del model, tokenizer
        return min(row["val_loss"] for row in loss_history)

    study = optuna.create_study(
        direction="minimize",
        pruner=optuna.pruners.HyperbandPruner(
            min_resource=1, max_resource=int(config.epochs), reduction_factor=3,
        ),
    )
    study.optimize(objective, n_trials=n_trials, gc_after_trial=True)
    best_params = study.best_params
    best = study.best_trial
    best_step = min(best.intermediate_values, key=best.intermediate_values.get)
    jsd = best.user_attrs.get("val_jsd", {}).get(best_step)
    jsd_text = "" if jsd is None else f", validation JSD {jsd:.4f}"
    print(f"Selected {best_params} (validation loss {study.best_value:.4f}{jsd_text})")
    return best_params, study.trials


def save_trial_losses(path, trials):
    """Write validation loss and JSD for every reported trial epoch."""
    path.parent.mkdir(exist_ok=True)
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["trial", *TUNED_PARAMS, "state", "epoch", "val_loss", "val_jsd"])
        for trial in trials:
            params = [trial.params[name] for name in TUNED_PARAMS]
            val_jsd = trial.user_attrs.get("val_jsd", {})
            for epoch, val_loss in sorted(trial.intermediate_values.items()):
                writer.writerow([trial.number, *params, trial.state.name, epoch, val_loss, val_jsd.get(epoch, "")])


def main():
    parser = argparse.ArgumentParser(description="Train a DiCo-NLI track 1 classifier")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--model", choices=MODEL_IDS, help="Train and evaluate a model")
    mode.add_argument("--evaluate-saved", type=int, metavar="ID", help="Evaluate the saved model for a result ID")
    parser.add_argument("--save", action="store_true", help="Save the trained model and tokenizer in saved_models")
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--patience", type=int, default=3, help="Stop after this many epochs without validation weighted F1 improvement (default: 3)")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--pair-batches", dest="pair_batch_layout", nargs="?", const="mixed", choices=PAIR_BATCH_LAYOUTS,
                        help="Keep reversed pairs together using mixed (default when enabled) or grouped batches")
    parser.add_argument("--consistency-weight", type=float, default=0.0,
                        help="Weight of the directional consistency loss (requires --pair-batches)")
    parser.add_argument("--consistency-mode", choices=("cumulative", "percentage"), default="cumulative",
                        help="Combine CE and JSD cumulatively (default) or as a weighted percentage")
    parser.add_argument("--consistency-target", choices=("current", "past"), default="current",
                        help="Compare with the partner's current prediction (default) or a running average "
                             "of its predictions from earlier epochs")
    parser.add_argument("--ema-decay", type=float, default=0.6,
                        help="Decay of the running average used by --consistency-target past (default: 0.6)")
    parser.add_argument("--target-warmup-epochs", type=int, default=1,
                        help="Epochs that use the current target before switching to the past target (default: 1)")
    parser.add_argument("--decompose", action="store_true",
                        help="Train a binary entailment classifier in both directions")
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--tune-trials", type=int, metavar="N", default=0,
                        help="Tune learning rate, batch size, weight decay and warmup with N Optuna Hyperband trials")
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--warmup-ratio", type=float, default=0.0,
                        help="Fraction of training steps for linear learning-rate warmup (default: 0)")
    parser.add_argument("--seed", type=int, default=BASE_SEED,
                        help=f"Random seed for reproducibility (default: {BASE_SEED})")
    parser.add_argument("--num-seeds", type=int, default=1, metavar="N",
                        help="Number of runs; run i uses seed + i (default: 1)")
    parser.add_argument("--deterministic", action="store_true",
                        help="Force deterministic CUDA kernels for bit-for-bit reruns (slower)")
    parser.add_argument("--precision", choices=("float32", "float16", "bfloat16"), default="float32")
    parser.add_argument("--train-limit", type=int, metavar="N",
                        help="Train on a fixed random subset of N training rows (for quick tests only)")
    args = parser.parse_args()
    pair_batches = args.pair_batch_layout is not None
    if args.num_seeds < 1:
        parser.error("--num-seeds must be at least 1")
    if args.tune_trials < 0:
        parser.error("--tune-trials must be nonnegative")
    if args.tune_trials:
        if args.model is None or args.num_seeds != 1:
            parser.error("--tune-trials requires --model and --num-seeds 1")
        if not args.epochs.is_integer() or args.epochs < 1:
            parser.error("--tune-trials requires a positive integer --epochs")
    if args.train_limit is not None and args.train_limit < 1:
        parser.error("--train-limit must be at least 1")
    if not math.isfinite(args.consistency_weight) or args.consistency_weight < 0:
        parser.error("--consistency-weight must be finite and nonnegative")
    if args.consistency_mode == "percentage" and args.consistency_weight > 1:
        parser.error("--consistency-weight must be between 0 and 1 in percentage mode")
    if args.consistency_weight and not pair_batches:
        parser.error("--consistency-weight requires --pair-batches")
    if args.consistency_target == "past":
        if not args.consistency_weight:
            parser.error("--consistency-target past requires a positive --consistency-weight")
        if args.decompose:
            parser.error("--consistency-target past does not support --decompose yet")
        if not 0 <= args.ema_decay < 1:
            parser.error("--ema-decay must be at least 0 and below 1")
        if args.target_warmup_epochs < 0:
            parser.error("--target-warmup-epochs must be nonnegative")
    if pair_batches and args.batch_size < 2 and not args.tune_trials:
        parser.error("--pair-batches requires --batch-size of at least 2")
    seed_list = [args.seed + i for i in range(args.num_seeds)]
    project_dir = Path(__file__).resolve().parent
    if args.evaluate_saved is not None:
        if args.save:
            parser.error("--save cannot be used with --evaluate-saved")
        if (args.num_seeds != 1 or args.deterministic or args.seed != BASE_SEED
                or args.train_limit is not None or pair_batches or args.decompose):
            parser.error("Training options cannot be used with --evaluate-saved")
        paths = list((project_dir / "saved_models").glob(f"{args.evaluate_saved}_*"))
        if len(paths) != 1 or not paths[0].is_dir():
            parser.error(f"No unique saved model found for result ID {args.evaluate_saved}")
        model, tokenizer, settings = load_saved_model(paths[0])
        report = evaluate(model, tokenizer, max_length=settings["max_length"], batch_size=settings["batch_size"],
                          decompose=settings.get("decompose", False))
        print_report(report)
        return
    train_path = project_dir / "data/train.csv"
    if not train_path.is_file():
        parser.error(f"Cleaned training data not found at {train_path}. Run python PreProcessing.py first.")
    training_data = read_transform_dico(train_path, include_pair_ids=pair_batches)
    _, pairs, labels = training_data[:3]
    pair_ids = training_data[3] if pair_batches else None
    if args.train_limit is not None and args.train_limit < len(labels):
        # Same subset for every seed and every call, so test runs stay comparable.
        keep = np.sort(np.random.default_rng(BASE_SEED).choice(len(labels), args.train_limit, replace=False))
        print(f"Training on {args.train_limit} of {len(labels)} training rows (--train-limit)")
        pairs, labels = pairs[keep], labels[keep]
        if pair_ids is not None:
            pair_ids = pair_ids[keep]
    val_path = project_dir / "data/val.csv"
    if not val_path.is_file():
        parser.error(f"Validation data not found at {val_path}. Run python PreProcessing.py first.")
    _, val_pairs, val_labels, val_pair_ids = read_transform_dico(val_path, include_pair_ids=True)
    group_id, runs = None, []
    for index, seed in enumerate(seed_list, start=1):
        if len(seed_list) > 1:
            print(f"\n=== Run {index}/{len(seed_list)} with seed {seed} ===")
        config = TrainingConfig(model=args.model, epochs=args.epochs, batch_size=args.batch_size,
                                learning_rate=args.learning_rate, max_length=args.max_length,
                                gradient_accumulation_steps=args.gradient_accumulation_steps,
                                weight_decay=args.weight_decay, seed=seed,
                                precision=args.precision, patience=args.patience,
                                deterministic=args.deterministic, train_limit=args.train_limit,
                                warmup_ratio=args.warmup_ratio, pair_batches=pair_batches,
                                consistency_weight=args.consistency_weight, consistency_mode=args.consistency_mode,
                                pair_batch_layout=args.pair_batch_layout or "mixed", decompose=args.decompose,
                                consistency_target=args.consistency_target, ema_decay=args.ema_decay,
                                target_warmup_epochs=args.target_warmup_epochs)
        trials = []
        if args.tune_trials:
            best_params, trials = tune_hyperparameters(
                pairs, labels, val_pairs, val_labels, config, args.tune_trials, pair_ids=pair_ids,
                val_pair_ids=val_pair_ids,
            )
            config = replace(config, **best_params)
        model, tokenizer, loss_history, best_epoch = train_encoder(
            pairs, labels, val_pairs, val_labels, config, pair_ids=pair_ids, val_pair_ids=val_pair_ids,
        )
        print_loss_history(loss_history, args.consistency_weight, args.consistency_mode)
        best_validation = next(row for row in loss_history if row["epoch"] == best_epoch)
        negative = best_validation["val_per_label"]["NEGATIVE_OTHER"]
        print(f"Validation at epoch {best_epoch:g} | weighted F1 {best_validation['val_f1']:.4f} | "
              f"NEGATIVE_OTHER precision {negative['precision']:.4f}, recall {negative['recall']:.4f}, F1 {negative['f1']:.4f}")
        report = evaluate(model, tokenizer, max_length=config.max_length, batch_size=config.batch_size,
                          decompose=config.decompose)
        # All runs from one call share the first run's ID as group_id.
        result_id = append_result(report, asdict(config), loss_history, best_epoch, group_id=group_id)
        group_id = group_id or result_id
        print(f"Saved result {result_id} (group {group_id}, seed {seed}) to results.csv")
        runs.append({"id": result_id, "seed": seed, "weighted_f1": report.weighted_f1,
                     "soft_cons": report.soft_cons, "hard_cons": report.hard_cons,
                     "accuracy": report.classification.accuracy})
        if args.save:
            target = project_dir / "saved_models" / f"{result_id}_{args.model}_seed{seed}"
            target.mkdir(parents=True, exist_ok=False)
            model.save_pretrained(target)
            tokenizer.save_pretrained(target)
            (target / "training_config.json").write_text(json.dumps(asdict(config), indent=2), encoding="utf-8")
            print(f"Saved model to {target}")
            if trials:
                saved_log_path = project_dir / "tuning_runs" / f"{target.name}.csv"
                save_trial_losses(saved_log_path, trials)
                print(f"Saved trial validation losses to {saved_log_path}")
        # Free GPU memory before the next seed loads a fresh model.
        del model, tokenizer
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass
    if len(runs) > 1:
        print_seed_summary(runs)


if __name__ == "__main__":
    main()

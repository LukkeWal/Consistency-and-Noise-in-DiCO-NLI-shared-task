"""Run B part 2: turn the tuned runs of part 1 into setups for more seeds with the same settings.

Usage (from the repository root, after part 1 finished):
    python merge_results.py runs/setups_B_tune_*/results.csv --output results_B_tune.csv
    python habrok/make_seed_setups.py results_B_tune.csv            # seeds 43-44 -> habrok/setups_B_seeds.txt

Each result row holds the settings that the final training of that run used, including the
learning rate, batch size, weight decay and warmup that Hyperband selected.
"""
import argparse
import csv
from pathlib import Path

FLAGS = [  # (results column, Main.py flag)
    ("model", "--model"), ("epochs", "--epochs"), ("batch_type", "--batch-type"),
    ("batch_size", "--batch-size"), ("learning_rate", "--learning-rate"), ("weight_decay", "--weight-decay"),
    ("warmup_ratio", "--warmup-ratio"), ("annealing_reference_epochs", "--annealing-reference-epochs"),
    ("annealing_weight", "--annealing-weight"), ("annealing_type", "--annealing-type"),
    ("annealing_warmup_ratio", "--annealing-warmup-ratio"), ("loss_function", "--loss-function"),
    ("consistency_target", "--consistency-target"), ("ema_decay", "--ema-decay"),
    ("target_warmup_epochs", "--target-warmup-epochs"), ("max_length", "--max-length"),
    ("patience", "--patience"), ("precision", "--precision"),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("results", type=Path, help="merged results.csv of part 1")
    parser.add_argument("--seed", type=int, default=43, help="first new seed (default: 43)")
    parser.add_argument("--num-seeds", type=int, default=2, help="number of new seeds (default: 2)")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "setups_B_seeds.txt")
    args = parser.parse_args()
    with args.results.open(encoding="utf-8-sig", newline="") as source:
        rows = list(csv.DictReader(source))
    lines = [f"# Run B part 2: settings selected in {args.results.name}, seeds {args.seed}-"
             f"{args.seed + args.num_seeds - 1}. Made by habrok/make_seed_setups.py."]
    for row in rows:
        options = [f"{flag} {row[column]}" for column, flag in FLAGS if row.get(column) not in (None, "")]
        lines.append(" ".join(options) + f" --seed {args.seed} --num-seeds {args.num_seeds}")
    args.output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{args.output}: {len(rows)} setup lines")


if __name__ == "__main__":
    main()

"""Write the setups files for the consistency grid (runs B and C).

Usage (from the repository root):
    python habrok/make_setups.py                         # warmup ratios 0 0.3 0.5 0.8 1
    python habrok/make_setups.py --ratios 0 0.25 0.5 0.75 1

Writes:
    habrok/setups_C.txt        no tuning: each model's tuned baseline settings, seeds 42-44 (148 lines)
    habrok/setups_B_tune.txt   Hyperband (100 trials) per setup on seed 42 (144 lines)
Part 2 of B (seeds 43-44 with the settings found) is made afterwards by make_seed_setups.py.
"""
import argparse
from pathlib import Path

# Tuned on seed 42 by the Habrok baselines of 22 Dec 2026 (100 Hyperband trials, 6 epochs).
BASELINES = {
    "deberta-v3-base": dict(batch_size=8, learning_rate=2.410762567662919e-05,
                            weight_decay=0.00012056865031483093, warmup_ratio=0.06627524354109984, best_epoch=4),
    "modernbert-base": dict(batch_size=8, learning_rate=4.4620435824808476e-05,
                            weight_decay=0.001967964014802727, warmup_ratio=0.09881865472758698, best_epoch=5),
    "gte-en-mlm-base": dict(batch_size=16, learning_rate=9.96036582611639e-05,
                            weight_decay=0.0012336638209932706, warmup_ratio=0.02396008665840159, best_epoch=6),
    "bert-base-uncased": dict(batch_size=8, learning_rate=5.842693429416065e-05,
                              weight_decay=0.0002810671121223497, warmup_ratio=0.013877566758437033, best_epoch=6),
}
COMMON = "--epochs 6 --batch-type stratified"
WEIGHT = 100


def grid(ratios):
    """All consistency variations. At ratio 0 the weight is full from step 0, so linear == gaussian."""
    for loss in ("jsd", "kld"):
        for kind in ("linear", "gaussian"):
            for ratio in ratios:
                if float(ratio) == 0 and kind == "gaussian":
                    continue
                for target in ("current", "past"):
                    yield (f"--annealing-weight {WEIGHT} --annealing-type {kind} --annealing-warmup-ratio {ratio} "
                           f"--loss-function {loss} --consistency-target {target}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ratios", nargs="+", default=["0", "0.3", "0.5", "0.8", "1"])
    args = parser.parse_args()
    here = Path(__file__).resolve().parent

    c_lines = ["# Run C: no tuning, tuned baseline settings per model, seeds 42-44 (one task = 3 seeds).",
               "# Made by habrok/make_setups.py. Baselines (annealing weight 0) included on the same seeds."]
    b_lines = ["# Run B part 1: Hyperband (100 trials) per setup on seed 42. Made by habrok/make_setups.py.",
               "# Afterwards: python habrok/make_seed_setups.py ... -> setups_B_seeds.txt (seeds 43-44)."]
    for model, base in BASELINES.items():
        tuned = (f"--batch-size {base['batch_size']} --learning-rate {base['learning_rate']!r} "
                 f"--weight-decay {base['weight_decay']!r} --warmup-ratio {base['warmup_ratio']!r}")
        reference = f"--annealing-reference-epochs {base['best_epoch']}"
        c_lines.append(f"--model {model} {COMMON} {tuned} --annealing-weight 0 --seed 42 --num-seeds 3")
        for variation in grid(args.ratios):
            c_lines.append(f"--model {model} {COMMON} {tuned} {reference} {variation} --seed 42 --num-seeds 3")
            b_lines.append(f"--model {model} {COMMON} {reference} {variation} --tune-trials 100 --seed 42")
    for name, lines in (("setups_C.txt", c_lines), ("setups_B_tune.txt", b_lines)):
        (here / name).write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"{name}: {sum(not line.startswith('#') for line in lines)} setup lines")


if __name__ == "__main__":
    main()

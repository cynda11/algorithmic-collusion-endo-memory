"""Run the pricing experiment, one ordered memory pair at a time."""
import argparse
import csv
from itertools import product
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent
BINARY = ROOT / "target/release/pricing"


def run(t, a, b, count, workers, directory, seed=1, save=False):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "per_seed.csv"
    command = [BINARY, "--m1", a, "--m2", b, "--k", 6, "--n-actions", 5,
               "--t", t, "--tail", 100000 if t >= 10000000 else 10000,
               "--seed_start", seed, "--n_seeds", count, "--workers", workers,
               "--csv", path]
    if save:
        command.extend(["--save-q-dir", directory])
    if not path.exists():
        subprocess.run(list(map(str, command)), check=True)
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    if [int(r["seed"]) for r in rows] != list(range(seed, seed + count)) or any(
        tuple(int(r[k]) for k in ("t", "m1", "m2", "n_actions", "tail")) !=
        (t, a, b, 5, 100000 if t >= 10000000 else 10000) for r in rows
    ):
        raise ValueError(f"Incomplete or incompatible run in {directory}. Move it aside before retrying.")
    if save and not all((directory / f"Q{i}_seed_{seed}.csv").is_file() for i in (1, 2)):
        raise ValueError(f"Missing policy tables in {directory}. Move it aside before retrying.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=["smoke", "1M", "3M", "10M", "100M", "examples"])
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    root = ROOT / "runs"
    if args.experiment == "smoke":
        run(12000, 1, 4, 2, args.workers, root / "smoke")
    elif args.experiment == "examples":
        for m, seed in [(1, 1), (1, 4), (2, 3), (3, 1), (4, 1), (5, 1)]:
            directory = root / "runs_T100M_rust/q_tables" / f"m1-1_m2-{m}_seed-{seed}"
            run(100000000, 1, m, 1, 1, directory, seed, True)
    else:
        t = int(args.experiment[:-1]) * 1000000
        pairs = list(product(range(5), repeat=2))
        if t == 100000000:
            pairs.extend([(1, 5), (5, 1)])
        for a, b in pairs:
            directory = root / f"runs_T{args.experiment}_rust" / f"m1-{a}_m2-{b}"
            run(t, a, b, 1000, args.workers, directory)


if __name__ == "__main__":
    main()

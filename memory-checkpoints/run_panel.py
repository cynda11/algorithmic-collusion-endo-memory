#!/usr/bin/env python3
"""Run the matched-seed panel and combine results without third-party Python packages."""

import argparse
import csv
import fcntl
import hashlib
import json
import os
import subprocess
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

PROJECT = Path(__file__).resolve().parent


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"No completed rows for {path.name}")
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def source_digest():
    digest = hashlib.sha256()
    for path in [PROJECT / "Cargo.toml", PROJECT / "Cargo.lock",
                 *sorted((PROJECT / "src").glob("*.rs"))]:
        digest.update(path.read_bytes())
    return digest.hexdigest()


def completed_files(directory):
    if not directory.is_dir():
        return False
    if not all((directory / name).is_file() for name in ("checkpoints.csv", "per_seed.csv")):
        raise ValueError(f"Incomplete published result: {directory}")
    return True


def run_seed(binary, root, settings, m2, seed):
    scenario = root / f"m1-1_m2-{m2}"
    scenario.mkdir(exist_ok=True)
    name = f"seed-{seed:04}"
    destination = scenario / name
    if completed_files(destination):
        return f"(1,{m2}) seed={seed}: already complete"

    save_q = settings["save_q"]
    with tempfile.TemporaryDirectory(prefix=f".{name}-", dir=scenario) as staging:
        command = [
            str(binary), "--seed", str(seed), "--m2", str(m2), "--out", staging,
            "--periods", str(settings["periods"]),
            "--checkpoint-every", str(settings["checkpoint_every"]),
            "--tail", str(settings["tail"]),
            "--replay-steps", str(settings["replay_steps"]),
            "--replay-tail", str(settings["replay_tail"]),
        ]
        if save_q == "all" or isinstance(save_q, list) and seed in save_q:
            command.append("--save-q")
        if settings["final_nash"]:
            command.append("--final-nash")
            if settings["nash_periods"] is not None:
                command.extend(("--nash-periods", str(settings["nash_periods"])))

        log = scenario / f"{name}.log"
        with log.open("a") as stream:
            subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=True)
        Path(staging).rename(destination)

    terminal = read_csv(destination / "per_seed.csv")[0]
    return f"(1,{m2}) seed={seed}: {float(terminal['elapsed_seconds']):.1f}s"


def is_monopoly(row):
    return row["replay_reaches_monopoly"] == "true"


def fraction(numerator, denominator):
    return numerator / denominator if denominator else ""


def group_by(rows, keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(int(row[key]) for key in keys)].append(row)
    return sorted(groups.items())


@dataclass
class CheckpointTotals:
    previous_period: int | None
    n: int = 0
    actual_monopoly: float = 0.0
    replay_monopoly: int = 0
    replay_ties: int = 0
    q_gap: float = 0.0
    q_unique: int = 0
    n_matched: int = 0
    eligible_enter: int = 0
    eligible_exit: int = 0
    entered: int = 0
    exited: int = 0

    def add(self, row, was_monopoly):
        monopoly = is_monopoly(row)
        self.n += 1
        self.actual_monopoly += float(row["actual_monopoly_share"])
        self.replay_monopoly += monopoly
        self.replay_ties += row["replay_tie_seen"] == "true"
        self.q_gap += float(row["q1_monopoly_gap"])
        self.q_unique += row["q1_monopoly_unique_best"] == "true"
        if was_monopoly is not None:
            self.n_matched += 1
            if was_monopoly:
                self.eligible_exit += 1
                self.exited += not monopoly
            else:
                self.eligible_enter += 1
                self.entered += monopoly

    def summary(self, key):
        m1, m2, period = key
        return {
            "m1": m1, "m2": m2, "period": period, "previous_period": self.previous_period,
            "n_seeds": self.n,
            "mean_actual_monopoly_share": self.actual_monopoly / self.n,
            "replay_monopoly_share": self.replay_monopoly / self.n,
            "replay_tie_share": self.replay_ties / self.n,
            "mean_q1_monopoly_gap": self.q_gap / self.n,
            "q1_monopoly_unique_best_share": self.q_unique / self.n,
            "n_matched": self.n_matched,
            "n_eligible_enter": self.eligible_enter,
            "n_eligible_exit": self.eligible_exit,
            "n_enter": self.entered,
            "n_exit": self.exited,
            "enter_rate_among_eligible": fraction(self.entered, self.eligible_enter),
            "exit_rate_among_eligible": fraction(self.exited, self.eligible_exit),
            "net_entry_share_of_matched": fraction(self.entered - self.exited, self.n_matched),
        }


def final_summary(terminal):
    output = []
    numeric_columns = ("avg_price1", "avg_price2", "avg_profit1", "avg_profit2",
                       "avg_transaction_price", "avg_consumer_surplus", "actual_monopoly_share",
                       "q1_monopoly_gap", "elapsed_seconds")
    for (m1, m2), rows in group_by(terminal, ("m1", "m2")):
        evaluated = [row for row in rows if row["is_nash_strict_greedy"]]
        output.append({
            "m1": m1, "m2": m2, "n_seeds": len(rows), "n_nash_evaluated": len(evaluated),
            "replay_monopoly_share": mean(map(is_monopoly, rows)),
            "strict_nash_share": fraction(
                sum(row["is_nash_strict_greedy"] == "true" for row in evaluated), len(evaluated)
            ),
            **{f"mean_{key}": mean(float(row[key]) for row in rows) for key in numeric_columns},
        })
    return output


def aggregate(root):
    paths = [path for path in sorted(root.glob("m1-1_m2-*/seed-*")) if completed_files(path)]
    if not paths:
        raise ValueError(f"No completed runs in {root}")

    terminal, totals = [], {}
    checkpoint_count = 0
    temporary = root / "checkpoints.tmp"
    with temporary.open("w", newline="") as stream:
        writer = None
        for path in paths:
            (result,) = read_csv(path / "per_seed.csv")
            terminal.append(result)
            previous_period, previous_monopoly = None, None
            with (path / "checkpoints.csv").open(newline="") as checkpoint_stream:
                rows = csv.DictReader(checkpoint_stream)
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=rows.fieldnames)
                    writer.writeheader()
                for row in rows:
                    key = tuple(int(row[field]) for field in ("m1", "m2", "period"))
                    period = key[2]
                    if previous_period is not None and period <= previous_period:
                        raise ValueError(f"Unordered checkpoints in {path}")
                    if key not in totals:
                        totals[key] = CheckpointTotals(previous_period)
                    group = totals[key]
                    if group.previous_period != previous_period:
                        raise ValueError(f"Checkpoint schedule differs in {path}")
                    group.add(row, previous_monopoly)
                    writer.writerow(row)
                    checkpoint_count += 1
                    previous_period, previous_monopoly = period, is_monopoly(row)
            if previous_period != int(result["t"]):
                raise ValueError(f"Missing terminal checkpoint in {path}")
    temporary.replace(root / "checkpoints.csv")
    write_csv(root / "per_seed.csv", terminal)
    write_csv(root / "checkpoint_summary.csv", [totals[key].summary(key) for key in sorted(totals)])
    write_csv(root / "summary.csv", final_summary(terminal))
    print(f"Aggregated {len(terminal)} runs and {checkpoint_count} checkpoints in {root}", flush=True)


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("smoke", "pilot", "panel", "aggregate"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--binary", type=Path, default=PROJECT / "target/release/memory-checkpoints")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--seed-start", type=int, default=1)
    parser.add_argument("--seeds", type=int, default=20, help="Number per memory in panel mode")
    parser.add_argument("--memories", nargs="+", type=int, choices=range(1, 6), default=[1, 3, 5])
    parser.add_argument("--periods", type=int)
    parser.add_argument("--checkpoint-every", type=int)
    parser.add_argument("--tail", type=int)
    parser.add_argument("--replay-steps", type=int, default=1000)
    parser.add_argument("--replay-tail", type=int, default=100)
    parser.add_argument("--save-q", default="all", help="all, none, or comma-separated seed values")
    parser.add_argument("--final-nash", action="store_true")
    parser.add_argument("--nash-periods", type=int)
    return parser.parse_args()


def protocol(args):
    smoke = args.mode == "smoke"
    defaults = (12_000, 3_000, 1_000) if smoke else (100_000_000, 1_000_000, 100_000)
    periods, checkpoint, tail = (
        default if value is None else value
        for default, value in zip(defaults, (args.periods, args.checkpoint_every, args.tail))
    )
    if not (periods >= 2 and 1 <= tail <= min(periods, checkpoint)):
        raise ValueError("Require periods >= 2 and 1 <= tail <= min(periods, checkpoint-every)")
    if not 1 <= args.replay_tail <= args.replay_steps:
        raise ValueError("Require 1 <= replay-tail <= replay-steps")
    if args.nash_periods is not None and (not args.final_nash or args.nash_periods < 1):
        raise ValueError("--nash-periods requires --final-nash and must be positive")
    if args.jobs < 1 or args.seeds < 1 or not 0 <= args.seed_start <= 2**64 - args.seeds:
        raise ValueError("jobs and seeds must be positive, and the seed range must fit in u64")

    save_q = args.save_q if args.save_q in ("all", "none") else sorted(set(map(int, args.save_q.split(","))))
    return {
        "runner_source_sha256": source_digest(),
        "periods": periods, "checkpoint_every": checkpoint, "tail": tail,
        "replay_steps": args.replay_steps, "replay_tail": args.replay_tail,
        "save_q": save_q, "final_nash": args.final_nash, "nash_periods": args.nash_periods,
        "alpha": 0.3, "delta": 0.95, "grid_divisor": 6, "n_actions": 5,
        "training_tie_break": "uniform", "checkpoint_replay_tie_break": "lowest_price",
    }


def run(args, root):
    if args.mode == "aggregate":
        aggregate(root)
        return
    settings = protocol(args)
    manifest = root / "protocol.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != settings:
            raise ValueError(f"Different settings already in {manifest}. Choose another --out.")
    else:
        temp = manifest.with_suffix(".tmp")
        temp.write_text(json.dumps(settings, indent=2) + "\n")
        temp.replace(manifest)

    memories = sorted(set(args.memories))
    if args.mode == "pilot":
        memories = [memories[-1]]
    seed_count = args.seeds if args.mode == "panel" else 1
    jobs = [(m2, seed) for seed in range(args.seed_start, args.seed_start + seed_count) for m2 in memories]
    binary = args.binary.resolve(strict=True)
    print(f"Running or resuming {len(jobs)} run(s) using {args.jobs} worker(s) in {root}", flush=True)
    failures = []
    with ThreadPoolExecutor(max_workers=args.jobs) as executor:
        tasks = {executor.submit(run_seed, binary, root, settings, m2, seed): (m2, seed)
                 for m2, seed in jobs}
        try:
            for task in as_completed(tasks):
                m2, seed = tasks[task]
                try:
                    print(task.result(), flush=True)
                except (OSError, ValueError, subprocess.SubprocessError) as error:
                    failures.append((m2, seed))
                    print(f"(1,{m2}) seed={seed} failed: {error}. See the per-seed log.", flush=True)
        except KeyboardInterrupt:
            executor.shutdown(wait=True, cancel_futures=True)
            raise SystemExit("Stopped. Re-run the same command to continue from completed seeds.")

    if len(failures) < len(jobs) or list(root.glob("m1-1_m2-*/seed-*/per_seed.csv")):
        aggregate(root)
    if failures:
        raise SystemExit(f"{len(failures)} run(s) failed; run the same command to retry them.")


def main():
    args = options()
    default_output = "smoke" if args.mode == "smoke" else "panel"
    root = (args.out or PROJECT / "runs" / default_output).resolve()
    root.mkdir(parents=True, exist_ok=True)
    try:
        with (root / ".lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise ValueError(f"Another process is using {root}") from error
            run(args, root)
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from error


if __name__ == "__main__":
    main()

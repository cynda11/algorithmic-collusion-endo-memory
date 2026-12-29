#!/usr/bin/env python3
"""Rebuild the figure data and table rows for the 100M checkpoint panel."""

import csv
from pathlib import Path


HERE = Path(__file__).resolve().parent
PANEL = HERE.parent / "memory-checkpoints/runs/appendix-100m"
MEMORIES = range(1, 6)
CHECKPOINTS = range(1, 101)
SEEDS = range(1, 1001)
MILLION = 1_000_000


def checkpoint_index(row):
    period = int(row["period"])
    index, remainder = divmod(period, MILLION)
    if int(row["m1"]) != 1 or index not in CHECKPOINTS or remainder:
        raise ValueError(f"Unexpected checkpoint: {row}")
    return int(row["m2"]), index


def main():
    with (PANEL / "checkpoint_summary.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    summary = {checkpoint_index(row): row for row in rows}
    expected = {(m, k) for m in MEMORIES for k in CHECKPOINTS}
    if len(rows) != len(expected) or summary.keys() != expected or any(
        int(row["n_seeds"]) != len(SEEDS) for row in rows
    ):
        raise ValueError("Incomplete checkpoint summaries")

    positive = {key: set() for key in expected}
    observed = {key: set() for key in expected}
    with (PANEL / "checkpoints.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            key = checkpoint_index(row)
            seed = int(row["seed"])
            if seed in observed[key]:
                raise ValueError(f"Duplicate checkpoint: {key}, seed {seed}")
            observed[key].add(seed)
            if row["replay_reaches_monopoly"] == "true":
                positive[key].add(seed)
    if any(seeds != set(SEEDS) for seeds in observed.values()):
        raise ValueError("Incomplete matched-seed panel")
    for (m, k), row in summary.items():
        current = positive[m, k]
        if float(row["replay_monopoly_share"]) != len(current) / len(SEEDS):
            raise ValueError(f"Replay share disagrees with raw records: {(m, k)}")
        if k > 1:
            previous = positive[m, k - 1]
            counts = (len(current - previous), len(previous - current),
                      len(SEEDS) - len(previous), len(previous))
            names = ("n_enter", "n_exit", "n_eligible_enter", "n_eligible_exit")
            if counts != tuple(int(row[name]) for name in names):
                raise ValueError(f"Transition counts disagree with raw records: {(m, k)}")

    series = {
        "replay": ("replay_monopoly_share", 100),
        "actual": ("mean_actual_monopoly_share", 100),
        "qgap": ("mean_q1_monopoly_gap", 1),
    }
    ever, sustained = {}, {}
    for m in MEMORIES:
        seen = set()
        retained = set(SEEDS)
        for k in CHECKPOINTS:
            seen.update(positive[m, k])
            ever[m, k] = len(seen) / len(SEEDS)
        for k in reversed(CHECKPOINTS):
            retained.intersection_update(positive[m, k])
            sustained[m, k] = len(retained) / len(SEEDS)

    with (HERE / "checkpoint_panel.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        names = [*series, "ever", "sustained"]
        writer.writerow(["millions"] + [f"{name}{m}" for name in names for m in MEMORIES])
        for k in CHECKPOINTS:
            point_values = [
                f"{float(summary[m, k][column]) * scale:.6f}"
                for column, scale in series.values() for m in MEMORIES
            ]
            horizon_values = [
                f"{100 * fractions[m, k]:.1f}"
                for fractions in (ever, sustained) for m in MEMORIES
            ]
            writer.writerow([k, *point_values, *horizon_values])

    with (HERE / "checkpoint_panel_table.tex").open("w") as stream:
        for m in MEMORIES:
            transitions = [summary[m, k] for k in range(16, 31)]

            def pooled_rate(events, eligible):
                return (sum(int(row[events]) for row in transitions) /
                        sum(int(row[eligible]) for row in transitions))

            rates = [
                ever[m, 30], sustained[m, 30],
                len(positive[m, 100]) / len(SEEDS),
                pooled_rate("n_enter", "n_eligible_enter"),
                pooled_rate("n_exit", "n_eligible_exit"),
            ]
            stream.write(" & ".join([str(m)] + [f"{100 * rate:.1f}" for rate in rates]) + r" \\" + "\n")
        stream.write("\\bottomrule\n")


if __name__ == "__main__":
    main()

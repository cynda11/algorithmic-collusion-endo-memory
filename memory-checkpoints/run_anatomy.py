"""Reproduce constant monopoly runs and test both firms against frozen opponents."""
import argparse
import fcntl
import json
from concurrent.futures import ThreadPoolExecutor, as_completed

from run_panel import PROJECT, read_csv, run_seed, source_digest, write_csv

SOURCE = PROJECT / "runs/appendix-100m"
OUT = PROJECT / "runs/anatomy-100m"
BINARY = PROJECT / "target/release/memory-checkpoints"


def reproduce(original, settings):
    memory, seed = int(original["m2"]), int(original["seed"])
    run_seed(BINARY, OUT, settings, memory, seed)
    case = f"m1-1_m2-{memory}/seed-{seed:04}"
    result, = read_csv(OUT / case / "per_seed.csv")
    for key, value in original.items():
        if value and key != "elapsed_seconds" and result[key] != value:
            raise ValueError(f"{case}: mismatch in {key}")
    if result["is_nash_strict_greedy"] not in ("true", "false"):
        raise ValueError(f"{case}: missing Nash test")
    for firm in (1, 2):
        name = f"{case}/Q{firm}_seed_{seed}.csv"
        data = (OUT / name).read_bytes()
        if len(data.splitlines()) != 1 + 5 ** (1 if firm == 1 else memory):
            raise ValueError(f"Invalid table size: {name}")
        if (SOURCE / name).exists() and data != (SOURCE / name).read_bytes():
            raise ValueError(f"Different Q values: {name}")
        result[f"Q{firm}"] = name
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--select-only", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    lock = (OUT / "run.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    settings = json.loads((SOURCE / "protocol.json").read_text())
    if settings["runner_source_sha256"] != source_digest() or settings["periods"] != 100_000_000 or settings["tail"] != 100_000:
        raise ValueError("Unexpected source protocol")
    settings.update(save_q="all", final_nash=True, nash_periods=100_000_000)
    rows = read_csv(SOURCE / "per_seed.csv")
    selected = [r for r in rows if float(r["actual_monopoly_share"]) == 1]
    selected.sort(key=lambda r: (int(r["seed"]), int(r["m2"])))
    write_csv(OUT / "candidates.csv", selected)
    print(f"Selected {len(selected)} of {len(rows)}", flush=True)
    if args.select_only:
        return
    (OUT / "protocol.json").write_text(json.dumps(settings, indent=2))
    results = []
    with ThreadPoolExecutor(args.jobs) as pool:
        futures = [pool.submit(reproduce, r, settings) for r in selected]
        try:
            for future in as_completed(futures):
                results.append(future.result())
                if len(results) % 25 == 0 or len(results) == len(selected) or len(results) == 1:
                    results.sort(key=lambda r: (int(r["m2"]), int(r["seed"])))
                    passed = [r for r in results if r["is_nash_strict_greedy"] == "true"]
                    write_csv(OUT / "per_seed.csv", results)
                    if passed:
                        write_csv(OUT / "qualified.csv", passed)
                    print(f"Verified {len(results)}/{len(selected)}, strict Nash {len(passed)}", flush=True)
        except BaseException:
            for future in futures:
                future.cancel()
            raise


if __name__ == "__main__":
    main()

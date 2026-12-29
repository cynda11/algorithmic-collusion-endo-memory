# Algorithmic Collusion with Endogenous Memory
## A Meta-Game of Q-Learning Algorithm Design

Mateusz Zawisza and Krzysztof Siegieda

The Rust programs simulate two firms that take turns setting prices. Each firm uses a tabular Q-learning algorithm. Its memory is the number of recent pricing decisions it observes. The Python scripts estimate the memory game, track learned policies during training and evaluate deviations against frozen opponents.

This repository contains source code and dependency specifications. All commands below run from the repository root. They generate data locally. Neither Q-tables nor simulation outputs are distributed here.

## Installation and quick check

Use Linux, a C compiler and linker, stable Rust with Cargo, and Python 3.12 with venv. The checkpoint scripts use POSIX file locking. The two Rust packages have separate lockfiles. The main runner's manifest and lockfile were reconstructed from the archived Rust source and the checkpoint dependencies.

```bash
git clone https://github.com/cynda11/algorithmic-collusion-endo-memory.git
cd algorithmic-collusion-endo-memory
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cargo build --release --locked
cargo build --release --locked --manifest-path memory-checkpoints/Cargo.toml
python run_grid.py smoke
python memory-checkpoints/run_panel.py smoke --final-nash
```

The first check writes two rows for (1,4) to `runs/smoke/per_seed.csv`. The second runs one seed each for (1,1), (1,3) and (1,5), with four checkpoints per seed in `memory-checkpoints/runs/smoke/checkpoints.csv`. Both checks use 12,000 periods. Use the longer runs below for economic comparisons.

## One simulation

The following command runs the first seed of the baseline (1,4) experiment. It includes the two frozen-opponent evaluations.

```bash
mkdir -p runs/single
target/release/pricing --m1 1 --m2 4 --k 6 --n-actions 5 \
  --t 100000000 --tail 100000 --seed_start 1 --n_seeds 1 \
  --workers 1 --csv runs/single/per_seed.csv
```

The price index a denotes a/6 for a = 0,...,4. Set `--n-actions 5` explicitly when calling the binary. The default without this option includes prices up to 1. Learning starts from zero Q-values with learning rate 0.3 and per-period discount factor 0.95. Exploration decays exponentially to 0.000001 at the horizon. The update includes profits from two consecutive periods since the rival moves in between.

Use `target/release/pricing --help` for all options. To inspect the final self-play tables, add `--save-q-dir runs/single/q`. Use a separate directory for each memory pair because filenames contain only the firm and seed.

## Sections 4, 5 and 7: profits and memory choice

```bash
python run_grid.py 100M --workers 2
python payoffs.py runs/runs_T100M_rust
```

The first command runs seeds 1 through 1,000 for each of the 25 ordered pairs with memories 0 through 4, plus (1,5) and (5,1). This is 27,000 runs of 100 million periods before evaluation. Time a single run first. The main runner stores two price histories of one byte per price, about 200 MB per active worker at 100M, plus evaluation and runtime overhead. Workers run seeds in parallel within a pair.

Each pair has its own directory, e.g. `runs/runs_T100M_rust/m1-1_m2-4/`. The driver checks the seed range and basic settings before accepting a saved file. Rerunning skips completed pairs. Move an incomplete directory aside before retrying. Start a fresh output tree after changing model parameters or the code.

- `per_seed.csv` contains prices, profits, action values and diagnostic results for each seed. `summary.csv` aggregates the ordered pair.
- `avg_profit1` and `avg_profit2` average operating profits over the final window, including periods when the rival moves.
- `gamma1_greedy` and `gamma2_greedy` compare the maximum terminal self-play value with a new estimate against a frozen opponent. Both ratios must differ from one by less than 0.0001 for `is_nash_strict_greedy` to hold.
- `payoffs.py` averages firm 1's profit at (i,j) with firm 2's profit at (j,i) for the same seed. It reports the baseline payoff matrix, industry gains, numerical pass rates and pure equilibria. It uses all runs. The two extra memory-five entries do not define a complete six-action game.

For comparison, the baseline estimates give pure equilibria (1,4) and (4,1). Their industry gain is 97.35% of the distance from the static Nash profit of 5/72 to the monopoly profit of 1/8 per firm.

### Shorter horizons and appendix figures

```bash
python run_grid.py 1M --workers 2
python run_grid.py 3M --workers 2
python run_grid.py 10M --workers 2
python run_grid.py examples
python appendix-figures/audit_pricing_policies.py runs
python appendix-figures/generate_figures.py runs --output-dir runs/figures
```

The figure script needs all four horizons and the six saved examples. The audit needs only `examples`, which runs six individual 100M simulations and saves their Q-tables. The figure script uses 5,000 matched-seed draws for the memory-game bootstrap (seed 20261218).

The 3M runs average over the last 10,000 periods. The 10M and 100M runs use 100,000. The original 1M experiment used a separate benchmark implementation. `run_grid.py 1M` provides a Rust comparison with a 10,000-period window. Exact replication of the published 1M series requires the historical benchmark files. If present, the figure script reads these in preference to the Rust comparison:

```text
runs/bench/runs/bench/m1-I_m2-J/results.csv
runs/bench/runs/bench/opt/m1-I_m2-J__optimality.csv
```

Replace I and J with the memory lengths. The script joins the files by seed. The 1M benchmark archive is outside this repository.

## Section 6.2: changes during learning

The checkpoint runner fixes firm 1's memory at one. This experiment runs separately from the main grid. It records the current policies every million periods and replays them from the observed history.

```bash
python memory-checkpoints/run_panel.py panel --memories 1 2 3 4 5 \
  --seeds 1000 --jobs 2 --save-q none --out memory-checkpoints/runs/appendix-100m
python appendix-figures/summarize_checkpoint_panel.py
```

Expect 5,000 runs and 500,000 checkpoint observations. The aggregation writes `checkpoints.csv`, `checkpoint_summary.csv` and `per_seed.csv` in the output directory. The second command produces `checkpoint_panel.csv` and `checkpoint_panel_table.tex` in `appendix-figures/`. The protocol file records the settings and a source digest. Resume with the same command. An interrupted individual seed restarts from the beginning.

## Section 6.3: anatomy of collusion

After completing the checkpoint panel, run:

```bash
python memory-checkpoints/run_anatomy.py --jobs 2
python memory-checkpoints/export_anatomy.py
```

The first script reruns candidates with both prices equal to 1/2 throughout the last 100,000 periods, checks the terminal outcomes, and evaluates each firm against its frozen rival. The exporter checks the sample sizes before writing `anatomy-export/Anatomy-Q-100M.zip`. The paper has 3,418 candidates and 3,349 qualifying runs. The five respective counts are 296, 617, 749, 810 and 877.

If you already have the full archive, start here and set QZIP to its path. All three scripts write to `anatomy/`.

```bash
QZIP=anatomy-export/Anatomy-Q-100M.zip
python anatomy/analyze.py "$QZIP"
python anatomy/restricted.py "$QZIP"
python anatomy/summarize.py
```

The ZIP must contain `mapping.csv` at its root. Each row identifies the memory pair, seed and paths Q1 and Q2. A table for memory m has five action columns and 5^m rows. In the base-five representation of a zero-based row index, the first digit is the rival's latest price index and the last is the oldest observation.

| Script | Output and interpretation |
| --- | --- |
| analyze.py | seed_results.csv records price restoration, discounted deviation gains, basins of attraction and best responses over the relevant history. |
| restricted.py | restricted_results.csv evaluates all 3,125 deterministic stationary memory-one policies for firm 1. |
| summarize.py | seed_results_complete.csv joins the two analyses. summary_statistics.csv and contrasts.csv report estimates and intervals using 5,000 matched-seed bootstrap draws (seed 20261223). |

For firm i and forced price a/6, K entries count moves to permanent price restoration (−1 if absent) and G entries measure discounted gains. BR1 and BR2 subtract the focal value 2.5 from the full-history optimum. BR1_stationary uses the restricted policy class. The profitability threshold is 1e-8. These comparisons concern selected monopoly-pricing runs at the focal history. They cannot estimate error rates for the entire pricing experiment.

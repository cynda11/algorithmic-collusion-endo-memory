"""Recreate appendix figure PDFs from a copy of the experiment output.

From the project directory:
    python appendix-figures/generate_figures.py /path/to/mem
Dependencies: NumPy and Matplotlib.
The TikZ figures compile directly from their corresponding TeX files.
"""

from argparse import ArgumentParser
from pathlib import Path
import csv
from itertools import combinations_with_replacement, product
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
parser = ArgumentParser(description='Regenerate the six data-driven figures in the appendix.')
parser.add_argument('data_directory', type=Path, help='Root of the benchmark and simulation results')
parser.add_argument('--output-dir', type=Path, default=Path(__file__).resolve().parent)
args = parser.parse_args()
root = args.data_directory
assets = args.output_dir
assets.mkdir(parents=True, exist_ok=True)
profiles = list(combinations_with_replacement(range(5), 2))
ordered = list(product(range(5), repeat=2))
blue, orange, green, purple = ('#356aa0', '#ce6d35', '#228452', '#8869a1')
colors = [purple, orange, green, blue]
plt.rcParams.update({'font.size': 9, 'figure.dpi': 130, 'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.alpha': 0.24, 'axes.axisbelow': True})

def save(fig, name):
    fig.savefig(assets / f'{name}.pdf', bbox_inches='tight', pad_inches=0.07, metadata={'CreationDate': None, 'ModDate': None})
    plt.close(fig)

def read(p):
    with p.open() as f:
        return list(csv.DictReader(f))
data = {}
for t in (1, 3, 10, 100):
    for i, j in ordered:
        tag = f'm1-{i}_m2-{j}'
        if t == 1 and (root / 'bench/runs/bench').is_dir():
            bench = root / 'bench/runs/bench'
            train = read(bench / tag / 'results.csv')
            ev = {r['seed']: r for r in read(bench / 'opt' / f'{tag}__optimality.csv')}
            rows = [{**r, **ev[r['seed']]} for r in train]
        else:
            rows = read(root / f'runs_T{t}M_rust' / tag / 'per_seed.csv')
        rows.sort(key=lambda r: int(r['seed']))
        assert [int(r['seed']) for r in rows] == list(range(1, 1001))
        data[t, i, j] = {k: np.array([float(r[k]) for r in rows]) for k in ('avg_price1', 'avg_price2', 'avg_profit1', 'avg_profit2', 'gamma1_greedy', 'gamma2_greedy')}
        d = data[t, i, j]
        d['pass'] = np.array([r['is_nash_strict_greedy'].lower() == 'true' for r in rows])
        d['market'] = (d['avg_price1'] + d['avg_price2']) / 2
        d['gain'] = 100 * ((d['avg_profit1'] + d['avg_profit2']) / 2 - 5 / 72) / (1 / 8 - 5 / 72)
        d['error'] = np.maximum(abs(d['gamma1_greedy'] - 1), abs(d['gamma2_greedy'] - 1))
        assert np.array_equal(d['pass'], d['error'] < 0.0001)

def pooled(t, i, j, metric):
    a = data[t, i, j][metric]
    return a if i == j else np.r_[a, data[t, j, i][metric]]

def ecdf(ax, x, limits, color, ls='-'):
    if not len(x):
        return
    x = np.sort(x)
    ax.step(np.r_[min(x[0], limits[0]), x, max(x[-1], limits[1])], np.r_[0, np.arange(1, len(x) + 1) / len(x), 1], where='post', color=color, lw=1.35, ls=ls)

def grid(pairs, xlabel, limits, ticks, tick_labels=None):
    rows = (len(pairs) + 1) // 2
    fig, axes = plt.subplots(rows, 2, figsize=(7.1, 1.48 * rows + 1.6), squeeze=False)
    for (i, j), ax in zip(pairs, axes.flat):
        ax.set_title(f'({i}, {j})', loc='left', fontsize=10)
        ax.set_ylim(-0.02, 1.025)
        ax.set_yticks([0, 0.5, 1])
        ax.set_xlim(limits)
        ax.set_xticks(ticks, tick_labels)
    for ax in list(axes.flat)[len(pairs):]:
        ax.set_visible(False)
    fig.supxlabel(xlabel, y=0.077)
    fig.supylabel('Cumulative share of runs', x=0.018)
    fig.subplots_adjust(left=0.11, right=0.97, bottom=0.16, top=0.94,
                        hspace=0.63, wspace=0.32)
    return fig, axes


def footer_legend(fig, line_styles):
    handles = [Line2D([], [], color=color, ls=style, label=label)
               for color, style, label in line_styles]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.5, 0.008),
               ncol=len(handles), frameon=False)


def save_parts(name, pairs, split_at, xlabel, limits, ticks, styles, draw, tick_labels=None):
    for suffix, subset in [('', pairs[:split_at]), ('-b', pairs[split_at:])]:
        fig, axes = grid(subset, xlabel, limits, ticks, tick_labels)
        for (i, j), ax in zip(subset, axes.flat):
            draw(ax, i, j)
        footer_legend(fig, styles)
        save(fig, name + suffix)


price_styles = list(zip(colors, (':', '--', '-.', '-'), ('1M', '3M', '10M', '100M')))
sample_styles = [(blue, '-', 'All runs'), (orange, '--', 'Strict Nash runs')]
optimality_styles = [(orange, '--', '3M'), (green, '-.', '10M'), (blue, '-', '100M')]


def price_panel(ax, i, j):
    for t, (color, style, _) in zip((1, 3, 10, 100), price_styles):
        ecdf(ax, pooled(t, i, j, 'market'), (0, 2 / 3), color, ls=style)


def profit_panel(ax, i, j):
    gains = pooled(100, i, j, 'gain')
    passed = pooled(100, i, j, 'pass')
    ecdf(ax, gains, (-3, 103), blue)
    ecdf(ax, gains[passed], (-3, 103), orange, ls='--')
    if not any(passed):
        ax.text(0.98, 0.09, '0 qualifying runs', ha='right', transform=ax.transAxes, fontsize=8)


def gap_panel(ax, i, j):
    a, b = data[100, i, j], data[100, j, i]
    gaps = np.r_[a['avg_profit2'] - a['avg_profit1'], b['avg_profit1'] - b['avg_profit2']]
    passes = np.r_[a['pass'], b['pass']]
    ecdf(ax, gaps, (-0.13, 0.13), blue)
    ecdf(ax, gaps[passes], (-0.13, 0.13), orange, ls='--')
    ax.axvline(0, color='#666666', lw=0.8, ls=':')
    if not any(passes):
        ax.text(0.98, 0.09, '0 qualifying runs', ha='right', transform=ax.transAxes, fontsize=8)


def optimality_panel(ax, i, j):
    for t, (color, style, _) in zip((3, 10, 100), optimality_styles):
        errors = np.log10(np.maximum(1e-16, pooled(t, i, j, 'error')))
        ecdf(ax, errors, (-16, 1), color, ls=style)
    ax.axvline(-4, color='#555555', lw=0.85, ls=':')


save_parts('price-distributions', profiles, 8, r'End-of-run mean posted price $\bar p$',
           (0, 2/3), [0, 1/6, 1/3, 1/2, 2/3], price_styles, price_panel,
           ['0', '1/6', '1/3', '1/2', '2/3'])
save_parts('profit-distributions', profiles, 8, 'Industry profit gain (%)',
           (-3, 103), [0, 25, 50, 75, 100], sample_styles, profit_panel)
asymmetric = [(i, j) for i, j in profiles if i < j]
save_parts('profit-asymmetry', asymmetric, 5, 'Profit of deeper-memory firm minus profit of its rival',
           (-0.13, 0.13), [-0.1, -0.05, 0, 0.05, 0.1], sample_styles, gap_panel)
save_parts('optimality-distributions', profiles, 8,
           r'$\log_{10}\max(10^{-16},\max_i |\Gamma_i-1|)$',
           (-16, 1), [-16, -12, -8, -4, 0], optimality_styles, optimality_panel)
Z = np.empty((1000, 5, 5))
for i, j in ordered:
    Z[:, i, j] = (data[100, i, j]['avg_profit1'] + data[100, j, i]['avg_profit2']) / 2
rng = np.random.default_rng(20261218)
B = 5000
draws = []
for _ in range(B // 100):
    weights = rng.multinomial(1000, np.ones(1000) / 1000, size=100)
    draws.append((weights @ Z.reshape(1000, 25) / 1000).reshape(100, 5, 5))
A = np.concatenate(draws)
scale = 100 / (1 / 8 - 5 / 72)

def mixed(draw, i, j):
    mat = draw[:, i, :][:, :, j]
    k = len(i)
    vec = np.broadcast_to(np.r_[np.zeros(k), 1], (len(draw), k + 1))[..., None]
    lhs = np.tile(np.zeros((k + 1, k + 1)), (len(draw), 1, 1))
    lhs[:, :k, :k] = mat
    lhs[:, :k, -1] = -1
    lhs[:, -1, :k] = 1
    sol = np.linalg.solve(lhs, vec)[..., 0]
    ys = np.zeros((len(draw), 5))
    ys[:, j] = sol[:, :k]
    active = (ys[:, j] > 1e-10).all(axis=1)
    support = ((draw @ ys[..., None])[..., 0] <= sol[:, -1, None] + 1e-09).all(axis=1)
    return (ys, active & support)
sym, ok = mixed(A, [1, 2, 4], [1, 2, 4])
g1 = (A[:, 4, 1] - np.max(A[:, [0, 1, 2, 3], 1], axis=1)) * scale
g2 = (A[:, 1, 4] - np.max(A[:, [0, 2, 3, 4], 4], axis=1)) * scale
q = lambda z: tuple(np.quantile(z, [0.025, 0.5, 0.975]))
f, axs = plt.subplots(3, 1, figsize=(6.3, 7.1))
for ax, z, col, label, reference in [(axs[0], g1, blue, 'Gain from memory four over its strongest alternative against memory one (pp)', 0), (axs[1], g2, green, 'Gain from memory one over its strongest alternative against memory four (pp)', 0), (axs[2], sym[ok, 2] * 100, purple, 'Probability of memory two in the symmetric mixed equilibrium (%)', None)]:
    ax.hist(z, bins=32, color=col, alpha=0.84, weights=np.ones(len(z)) * 100 / len(z), edgecolor='white', linewidth=0.45)
    lo, md, hi = q(z)
    ax.axvline(md, color='#242424', lw=1, ls='--')
    ax.axvline(lo, color='#242424', lw=0.8, ls=':')
    ax.axvline(hi, color='#242424', lw=0.8, ls=':')
    if reference is not None:
        ax.set_xlim(left=min(0, ax.get_xlim()[0]))
    ax.set_xlabel(label)
    ax.set_ylabel('Draws (%)')
f.subplots_adjust(hspace=0.65)
save(f, 'bootstrap-equilibria')

def greedy_path(q, mem, who, dev, horizon=24):
    h = [3] * 5
    prices = [3, 3]
    stage = [prices.copy()]
    for t in range(horizon):
        active = (who + t) % 2
        row = np.dot(h[:mem[active]], 5 ** np.arange(mem[active] - 1, -1, -1))
        qa = q[active][row]
        ties = np.flatnonzero(qa == qa.max())
        assert len(ties) == 1, (mem, who, t, row, ties)
        action = dev if t == 0 else int(ties[0])
        prices[active] = action
        stage.append(prices.copy())
        h = [action] + h[:4]
    return np.array(stage)
cases = [(1, 4), (2, 3), (3, 1), (4, 1), (5, 1)]
for suffix, subset in [('', cases[:3]), ('-b', cases[3:])]:
    fig, axes = plt.subplots(len(subset), 2, figsize=(7.1, 1.9 * len(subset) + 1.35),
                             sharey=True, squeeze=False)
    for (mem2, seed), axis_row in zip(subset, axes):
        folder = root / f'runs_T100M_rust/q_tables/m1-1_m2-{mem2}_seed-{seed}'
        tables = [np.loadtxt(folder / f'Q{i}_seed_{seed}.csv', skiprows=1, delimiter=',')
                  for i in (1, 2)]
        for who, ax in enumerate(axis_row):
            path = greedy_path(tables, (1, mem2), who, 2)
            assert np.all(path[-6:] == 3)
            for firm, color, style in [(0, blue, '-'), (1, orange, '--')]:
                ax.step(np.arange(-1, 10), path[:11, firm], where='post',
                        linewidth=1.5, color=color, ls=style)
            ax.axvline(0, color='#555555', ls=':', linewidth=0.8)
            ax.set_ylim(-0.26, 4.35)
            ax.set_yticks(range(5), ['0', '1/6', '1/3', '1/2', '2/3'])
            ax.set_xticks([0, 2, 4, 6, 8])
            ax.set_title(f'$m_2={mem2}$, seed {seed}', loc='left', fontsize=10)
    fig.text(0.31, 0.97, 'Firm 1 cuts its price', ha='center', weight='bold')
    fig.text(0.76, 0.97, 'Firm 2 cuts its price', ha='center', weight='bold')
    fig.supxlabel('Periods from the price cut', y=0.079)
    fig.supylabel('Posted price', x=0.014)
    fig.subplots_adjust(left=0.105, right=0.97, bottom=0.18, top=0.89,
                        hspace=0.64, wspace=0.24)
    footer_legend(fig, [(blue, '-', 'Firm 1'), (orange, '--', 'Firm 2')])
    save(fig, 'deviation-paths' + suffix)

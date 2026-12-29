"""Symmetrize profits by seed and report the memory game on the baseline grid."""
import argparse
import csv
from itertools import product
from pathlib import Path
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path, help='e.g. runs/runs_T100M_rust')
    args = parser.parse_args()
    pairs = list(product(range(5), repeat=2))
    profit = np.empty((5, 5, 1000, 2))
    passed = np.empty((5, 5, 1000), dtype=bool)
    for i, j in pairs:
        path = args.directory / f'm1-{i}_m2-{j}' / 'per_seed.csv'
        with path.open() as stream:
            rows = sorted(csv.DictReader(stream), key=lambda r: int(r['seed']))
        if [int(r['seed']) for r in rows] != list(range(1, 1001)):
            raise ValueError(f'Expected seeds 1 through 1000 in {path}')
        for k,r in enumerate(rows):
            profit[i,j,k] = float(r['avg_profit1']), float(r['avg_profit2'])
            passed[i,j,k] = r['is_nash_strict_greedy'].lower() == 'true'
    z = (profit[:,:,:,0] + profit[:,:,:,1].swapaxes(0,1)) / 2
    u = z.mean(axis=2)
    gain = 100 * ((u + u.T) / 2 - 5/72) / (1/8 - 5/72)
    rate = 50 * (passed.mean(axis=2) + passed.mean(axis=2).T)
    print('Expected profit (own memory in rows, rival memory in columns)')
    print(u.round(6))
    print('Industry gain (%)')
    print(gain.round(2))
    print('Numerical Nash pass rate (%)')
    print(rate.round(2))
    best = u == u.max(axis=0)
    print('Pure equilibria:', [(i,j) for i,j in pairs if best[i,j] and best[j,i]])


if __name__ == '__main__':
    main()

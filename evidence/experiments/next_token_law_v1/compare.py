"""Compare the same withheld questions. No training or postprocessing of answers."""
import argparse
import csv
from pathlib import Path

import numpy as np
from data import X, D, N, BITS, IDS, data
from analyse import save


def affine_rank(x):
    # Rank of observed inputs with an intercept column, over the two-element field.
    a = np.column_stack([np.ones(len(x), dtype=int),x])
    rank = 0
    for j in range(a.shape[1]):
        choices = np.flatnonzero(a[rank:,j])
        if choices.size:
            k = rank + choices[0]
            a[[rank, k]] = a[[k, rank]]
            tail = a[rank+1:]
            tail[tail[:, j] == 1] ^= a[rank]
            rank += 1
    return rank


def compare(dirs, dest):
    _, small, y = data()
    _, large, z = data(True)
    assert large[small].all()
    for k in 'AB':
        assert np.array_equal(y[k],z[k])
    cases = ~large
    diff = (y['A'] != y['B']).any(1) & cases
    rows = []
    for tag, dr in zip(('base','expanded','continued'), dirs, strict=True):
        train = small if tag == 'base' else large
        rank = affine_rank(X[train])
        preds = {}
        for r in csv.DictReader((dr/'scores.csv').read_text().splitlines()):
            k, seed = r['language'],r['seed']
            if k not in 'AB':
                continue
            a = np.load(dr/f'{k}_{seed}.npy')
            assert a.shape == (D, N)
            preds[seed,k] = (a == y[k]).all(1)
        for seed in sorted(set(s for s,k in preds)):
            a,b = preds[seed,'A'],preds[seed,'B']
            rows.append(dict(stage=tag,seed=seed,train_size=train.sum(),affine_rank=rank,
                             common_test=cases.sum(),A=a[cases].sum(),B=b[cases].sum(),
                             disagree=diff.sum(),both_follow_own=(a & b & diff).sum()))
    save(dest,rows)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('dirs',nargs=3,type=Path)
    ap.add_argument('--dest',type=Path,required=True)
    args = ap.parse_args()
    compare(args.dirs,args.dest)

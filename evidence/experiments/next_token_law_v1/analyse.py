"""Complete Boolean functions from frozen greedy outputs, plus local controls."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from data import N, D, IDS, BITS, X, data


def mobius(y):
    # Multilinear polynomial over GF(2), including every degree from 0 to 16.
    coeff = y.copy()
    for bit in BITS:
        u = coeff.reshape(-1, 2, 1 << bit, N)
        u[:, 1] ^= u[:, 0]
    return coeff


def terms(y):
    assert (y <= 1).all()
    c = mobius(y)
    assert np.array_equal(mobius(c), y)
    return c


def local(train, y, k):
    # Fit an independent majority continuation per output position and suffix.
    # Free running. Ties including unseen contexts use the global majority.
    past = np.column_stack((X, np.full(D, 2), y))
    pred = past[:, :N+1]
    weights = 3**np.arange(k)
    for j in range(N):
        keys = past[train, N+1+j-k:N+1+j] @ weights
        votes = np.bincount(keys, weights=2*y[train,j]-1, minlength=3**k)
        majority = (votes > 0) | ((votes == 0) & (y[train,j].mean()>.5))
        pred = np.column_stack((pred, majority[pred[:, -k:] @ weights]))
    return pred[:, -N:]


def save(path, rows):
    with path.open('x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main(out):
    settings = json.loads((out/'meta.json').read_text())
    expand = settings.get('expand', False)
    ring, train, targets = data(expand)
    assert settings['ring'] == ring.tolist()
    with np.load(out/'language.npz') as d:
        assert np.array_equal(d['train'], train) and np.array_equal(d['x'], X)
        for key, y in targets.items():
            assert np.array_equal(y, d[key])
    stats, details, controls = [], [], []
    # Nearest stored prompt in Hamming distance, tie by integer id.
    distance = X.sum(1).astype('u1')
    known = IDS[train]
    nearest = np.concatenate([known[distance[part[:,None] ^ known].argmin(1)]
                              for part in np.array_split(IDS, 512)])
    assert (nearest[train]==known).all()
    for key, y in targets.items():
        if expand and key == 'shuffled':
            continue
        for k in (1, 4, 8, 'nearest'):
            b = local(train, y, k) if k != 'nearest' else y[nearest]
            controls.append(dict(language=key, suffix=k,
                exact_train=(b[train] == y[train]).all(1).sum(),
                exact_held=(b[~train] == y[~train]).all(1).sum(),
                tokens_held=(b[~train] == y[~train]).sum()))
    save(out/'controls.csv', controls)
    for row in csv.DictReader((out/'scores.csv').read_text().splitlines()):
        key, seed = row['language'], row['seed']
        y = targets[key]
        pred = np.load(out/f'{key}_{seed}.npy')
        assert int(row['held_exact']) == (pred[~train] == y[~train]).all(1).sum()
        assert int(row['train_exact']) == (pred[train] == y[train]).all(1).sum()
        # Do not round or discard errors in the truth table.
        correct = (pred == y).all(0)
        valid = (pred < 2).all(0)
        c = terms(np.where(valid, pred, 0))
        degrees = X.sum(1)
        stats.append(dict(seed=seed, language=key, correct_functions=correct.sum(),
                          invalid_functions=(~valid).sum(),
                          exact_two_input_xors=((c[1<<BITS].sum(0)==2)&
                                                 (c.sum(0)==2)&valid).sum(),
                          complementary_pairs_equal=(pred[:D//2]==pred[::-1][:D//2]).all(1).sum()))
        for j in BITS:
            where = np.flatnonzero(c[:, j])
            details.append(dict(seed=seed, language=key, position=j+1, exact=int(correct[j]),
                        held_errors=(pred[~train,j]!=y[~train,j]).sum(),
                        monomials=len(where) if valid[j] else 'nonbinary',
                        degree=degrees[where].max(initial=0) if valid[j] else 'nonbinary',
                        linear_terms=' '.join(map(str,np.flatnonzero(c[1<<BITS,j])+1))))
    assert len(stats) == (2 if expand else 3)*len(settings['seeds'])
    save(out/'laws.csv', stats)
    save(out/'coordinates.csv', details)
    print(*stats, sep='\n')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, required=True)
    main(ap.parse_args().out)

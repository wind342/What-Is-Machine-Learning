"""Generate two complete, different 16-symbol languages and a matched shuffle."""
import numpy as np

N = 16
D = 1 << N
BITS = np.arange(N)
IDS = np.arange(D)
X = ((IDS[:, None] >> BITS) & 1).astype(np.int64)


def pack(words):
    return words @ (1 << BITS)


def data(expand=False):
    rng = np.random.default_rng(142857)
    ring = rng.permutation(N)
    p = np.empty_like(ring)
    p[ring] = np.roll(ring, -1)
    q = np.argsort(p)
    # Full orbits retain every answer count under reversal. Complement pairs
    # always give the same answer and never straddle the split.
    shifts = [IDS]
    for _ in range(1, N):
        shifts.append(pack(X[shifts[-1]][:, p]))
    orbit = np.minimum.reduce(shifts + [D-1-s for s in shifts])
    keys, counts = np.unique(orbit, return_counts=True)
    train = np.isin(orbit, rng.choice(keys[counts == 2*N], 128, replace=False))
    assert train.sum() == 4096
    if expand:
        # Preserve the original questions, add 384 whole orbits.
        available = keys[(counts == 2*N) & ~train[keys]]
        train |= np.isin(orbit, rng.choice(available, 384, replace=False))
        assert train.sum() == 16384
    a, b = X ^ X[:, p], X ^ X[:, q]
    random = np.empty_like(a)
    for subset in (train, ~train):
        ii = np.flatnonzero(subset & (IDS < D//2))
        random[ii] = random[D-1-ii] = a[rng.permutation(ii)]
        assert np.array_equal(np.sort(pack(a[subset])), np.sort(pack(b[subset])))
        assert np.array_equal(np.sort(pack(a[subset])), np.sort(pack(random[subset])))
    assert not np.intersect1d(pack(a[train]), pack(a[~train])).size
    assert np.array_equal(orbit[IDS], orbit[IDS[::-1]])
    assert not np.any((a[train] == b[train]).all(1))
    for y in (a, b, random):
        # Each individual input symbol has zero covariance with every answer symbol.
        assert not ((2*X[train]-1).T @ (2*y[train]-1)).any()
    return ring, train, dict(A=a, B=b, shuffled=random)


if __name__ == '__main__':
    ring, train, targets = data()
    print('Cycle (zero based)', ring)
    for i in np.flatnonzero(train)[:2]:
        print(''.join(map(str, X[i])), {k: ''.join(map(str, y[i])) for k,y in targets.items()})
    print('Train and test', train.sum(), (~train).sum())

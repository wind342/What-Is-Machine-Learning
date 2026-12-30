"""Enumerate target-wise implications before training any weights."""
from collections import Counter
import csv
import hashlib
import itertools
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "output" / HERE.name
sys.path.insert(0, str(HERE.parent / "functional_elimination_v1"))
import experiment as net

STARTS = 128
SEED = 102
MASK = 65535


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def table(path, rows):
    with path.open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def census():
    weights = (np.arange(2**18)[:, None] >> np.arange(18)) & 1
    f, counts = np.unique(net.forward((2 * weights - 1).astype(np.int8)), return_counts=True)
    assert len(f) == 2112 and counts.sum() == 2**18
    return f, counts


def classes(f, mask):
    v = f[np.argsort(f & mask)]
    i = np.r_[0, np.flatnonzero(np.diff(v & mask)) + 1]
    n = np.diff(np.r_[i, len(v)])
    disagreement = np.bitwise_or.reduceat(v, i) ^ np.bitwise_and.reduceat(v, i)
    return v[i] & mask, n, MASK ^ mask ^ disagreement


def scan(f):
    positive, negative, maxima = [], [], []
    for k in range(11):
        best = 0
        for ids in itertools.combinations(range(16), k):
            m = sum(1 << i for i in ids)
            y, n, forced = classes(f, m)
            best = max(best, int(n[forced != 0].max(initial=0)))
            if k == 6:
                for j in np.flatnonzero(n == 20):
                    item = (m, int(y[j]), int(forced[j]))
                    (positive if item[2] else negative).append(item)
        maxima.append(best)
    # At >=11 examples, a forced unseen bit leaves <=4 free bits, hence <=16 tables.
    assert max(maxima) == 20 and len(positive) == 480 and len(negative) == 46080
    assert all(net.COUNT[h] == 4 for _, _, h in positive)
    return positive, negative, maxima


def match(positive, negative):
    k, label, _ = np.array(negative).T
    unused = np.ones(len(k), dtype=bool)
    rng = np.random.default_rng(302)
    pairs = []
    for m, y, h in positive:
        eligible = ((k & h) == 0) & (((label ^ y) & m & k) == 0)
        eligible &= (net.COUNT[label] == net.COUNT[y]) & (net.COUNT[k & m] == 4)
        j = rng.choice(np.flatnonzero(eligible & unused))
        unused[j] = False
        pairs.append(((m, y, h), negative[j]))
    return np.array(pairs)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    f, multiplicities = census()
    positive, negative, maxima = scan(f)
    pairs = match(positive, negative)
    rows = []
    for i, pair in enumerate(pairs):
        for arm, (mask, labels, forced) in enumerate(pair):
            good = (f & mask) == labels
            ones = ((f[good, None] & net.BITS) != 0).sum(0)
            assert good.sum() == 20
            fixed = (ones == 0) | (ones == 20)
            assert fixed @ net.BITS == mask | forced
            if arm == 0:
                assert np.all(ones[~fixed] == 10)
            for q in range(16):
                kind = "train" if mask & (1 << q) else ("forced" if fixed[q] else "open")
                rows.append(dict(pair=i, arm=arm, query=f"{q:04b}", kind=kind,
                                 compatible_ones=int(ones[q]), compatible_weights=int(multiplicities[good].sum())))
    table(OUT / "before.csv", rows)
    np.save(OUT / "pairs.npy", pairs)
    meta = dict(n_functions=len(f), max_functions_if_forced=maxima,
                n_four=len(positive), n_none=len(negative), n_pairs=len(pairs),
                seed_fit=SEED, starts=STARTS, budget=net.MAX_STEPS,
                hashes={name: digest(OUT / name) for name in ("before.csv", "pairs.npy")},
                engine=digest(Path(net.__file__)))
    (OUT / "plan.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
    print(meta)
    print(Counter((r['arm'], r['compatible_weights']) for r in rows[::16]))


if __name__ == "__main__":
    main()

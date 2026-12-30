"""Train with only six observations per network, then compare with the frozen census."""
import csv
import json
from pathlib import Path
import numpy as np
from prepare import OUT, STARTS, SEED, digest, net, table


def data(pairs):
    mask, labels = pairs[:, :, 0], pairs[:, :, 1]
    assert (net.COUNT[mask] == 6).all()
    assert (net.COUNT[labels[:, 0]] == net.COUNT[labels[:, 1]]).all()
    common = mask[:, 0] & mask[:, 1]
    assert (net.COUNT[common] == 4).all()
    assert not ((labels[:, 0] ^ labels[:, 1]) & common).any()
    assert not (pairs[:, 0, 2] & mask[:, 1]).any()
    ids = np.nonzero(mask[:, :, None] & net.BITS)[-1].reshape(*mask.shape, 6)
    y = (labels[:, :, None] >> ids) & 1
    return net.X[ids], y


def score(pairs, result):
    pred = net.forward(result['weights']).reshape(result['errors'].shape)
    m, y, _ = pairs.transpose(2, 0, 1)
    errors = net.COUNT[(pred ^ y[:, None, :]) & m[:, None, :]]
    assert np.array_equal(errors, result['errors'])
    ok = errors == 0
    result['predictions'] = pred
    np.savez_compressed(OUT / "fits.npz", **result)
    with (OUT / "before.csv").open(encoding="utf8") as s:
        rows = list(csv.DictReader(s))
    for row in rows:
        i, a, q = int(row['pair']), int(row['arm']), int(row['query'], 2)
        good = ok[i, :, a]
        values = (pred[i, :, a] >> q) & 1
        ones = int(values[good].sum())
        n = int(good.sum())
        row.update(fits=n, trained_ones=ones, trained_zeros=n-ones,
                   both_seen=int(0 < ones < n), same_queries=int(bool(pairs[i, 0, 2] & (1 << q))))
        if row['kind'] != 'open':
            assert ones == (int(row['compatible_ones']) // 20) * n
    table(OUT / "after.csv", rows)
    summary = []
    for a in (0, 1):
        arm = [r for r in rows if int(r['arm']) == a]
        by_task = np.array([r['both_seen'] for r in arm]).reshape(len(pairs), 16)
        reached = [len(np.unique(p[v])) for p, v in zip(pred[:, :, a], ok[:, :, a])]
        focus = [r for r in arm if r['same_queries']]
        assert len(focus) == len(pairs)*4
        target = pairs[:, 0, 2]
        if a == 0:
            expected = np.array([sum(1 << int(r['query'], 2) for r in focus
                                      if int(r['pair']) == i and int(r['compatible_ones']) == 20)
                                 for i in range(len(pairs))])
            focus_correct = ((pred[:, :, a] ^ expected[:, None]) & target[:, None]) == 0
            assert focus_correct[ok[:, :, a]].all()
        summary.append(dict(arm=a, runs=ok[:, :, a].size, train_fit=int(ok[:, :, a].sum()),
                            min_fits=int(ok[:, :, a].sum(1).min()),
                            distinct_functions=[min(reached), float(np.median(reached)), max(reached)],
                            open_queries=sum(r['kind']=='open' for r in arm),
                            open_both=int(by_task.sum()),
                            all_open_split=int((by_task.sum(1)==(6 if a==0 else 10)).sum()),
                            focus_both=sum(r['both_seen'] for r in focus),
                            focus_total=len(focus), focus_predictions=sum(r['fits'] for r in focus),
                            focus_correct_all_starts=int(focus_correct.sum()) if a==0 else None))
    (OUT / 'results.json').write_text(json.dumps(summary, indent=2), encoding='utf8')
    print(summary)


def main():
    meta = json.loads((OUT / 'plan.json').read_text())
    assert all(digest(OUT / name) == h for name, h in meta['hashes'].items())
    assert (meta['seed_fit'], meta['starts'], meta['budget']) == (SEED, STARTS, net.MAX_STEPS)
    assert digest(Path(net.__file__)) == meta['engine']
    pairs = np.load(OUT / "pairs.npy")
    x, y = data(pairs)
    result = net.train(x, y, STARTS, np.random.default_rng(SEED))
    score(pairs, result)


if __name__ == "__main__":
    main()

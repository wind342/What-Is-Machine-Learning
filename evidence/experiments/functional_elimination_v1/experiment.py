"""Exact function counts and paired bit-flip training of a 4-3-1 sign network."""
import itertools
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[2] / 'output' / Path(__file__).resolve().parent.name
# Four input signs and a fixed +1 to multiply the hidden bias.
X = np.array([row + (1,) for row in itertools.product((-1, 1), repeat=4)], dtype=np.int8)
BASE = (6, 7, 9, 11, 12, 13, 14, 15)
EXAMPLE = (sum(1 << j for j in BASE), 4747, 6077, 0, 1)
BITS = 1 << np.arange(16)
COUNT = np.array([k.bit_count() for k in range(65536)], dtype=np.uint8)
MAX_STEPS = 2048
SAMPLE = 256
ARMS = ('redundant', 'key_one', 'key_zero')


def forward(weights):
    """Direct evaluation of all 16 queries from actual binary weights."""
    w = weights.reshape(-1, 3, 6)
    hidden = np.sign(w[:, :, :5] @ X.T)
    return ((hidden * w[:, :, 5:]).sum(1) > 0).astype(np.int64) @ BITS


def census():
    w = np.arange(2**18)[:, None] >> np.arange(18) & 1
    functions, multiplicity = np.unique(forward((w*2-1).astype(np.int8)), return_counts=True)
    assert len(functions) == 2112 and multiplicity.sum() == 2**18
    mask = 0
    counts = [len(functions)]
    for j in BASE:
        mask |= 1 << j
        left = functions[(functions & mask) == (4747 & mask)]
        counts.append(len(left))
    assert counts == [2112, 1056, 446, 223, 54, 27, 7, 3, 2]
    assert list(left) == [4747, 6077]
    # Each group is one set of eight inputs and one labeling of those inputs.
    hist = np.zeros(17, dtype=int)
    bank = []
    for ids in itertools.combinations(range(16), 8):
        mask = sum(1 << i for i in ids)
        v = functions[np.argsort(functions & mask, kind='stable')]
        labels = v & mask
        start = np.r_[True, labels[1:] != labels[:-1]]
        pairs = np.flatnonzero(start[:-1] & ~start[1:] & np.r_[start[2:], True])
        size = COUNT[v[pairs] ^ v[pairs+1]]
        hist += np.bincount(size, minlength=17)
        for i in pairs[size == 6]:
            bank.append((mask, int(v[i]), int(v[i+1])))
    assert len(bank) == 167040 and hist.sum() == 504000
    assert EXAMPLE[:3] in bank
    bank.remove(EXAMPLE[:3])
    rng = np.random.default_rng(301)
    tasks = [EXAMPLE]
    for idx in rng.choice(len(bank), SAMPLE, replace=False):
        mask, a, b = bank[idx]
        common = int(rng.choice(np.flatnonzero(((mask | (a ^ b)) & BITS) == 0)))
        key = int(rng.choice(np.flatnonzero((a ^ b) & BITS)))
        if not a & (1 << key):
            a, b = b, a
        tasks.append((mask, a, b, common, key))
    info = dict(prefix=counts, weights=int(multiplicity.sum()), by_disagreements=hist.tolist(),
                tasks=tasks, seed_tasks=301, seed_fit=101, budget=MAX_STEPS, arms=ARMS)
    return info, functions


def observations(tasks):
    rows, labels = [], []
    for mask, a, b, common, key in tasks:
        base = list(np.flatnonzero(mask & BITS))
        assert len(base) == 8 and not (a ^ b) & mask and COUNT[a ^ b] == 6
        assert common not in base and not (a ^ b) & (1 << common)
        assert a & (1 << key) and not b & (1 << key)
        ids = np.array([base+[common], base+[key], base+[key]])
        y = (np.array([a, a, b])[:, None] >> ids) & 1
        assert (y[1] != y[2]).sum() == 1
        rows.append(X[ids])
        labels.append(y)
    return np.array(rows), np.array(labels)


def train(inputs, targets, seeds, rng):
    """No access to the two surviving functions or held answers inside this routine."""
    groups, arms, n, _ = inputs.shape
    trials = groups * seeds
    # Encode nine binary activations in a word. Cache just one neuron's response
    # to the nine observed inputs for its 32 possible incoming weight vectors.
    incoming = (((np.arange(32)[:, None] >> np.arange(5)) & 1)*2-1).astype(np.int8)
    bits = 1 << np.arange(n)
    hidden = ((inputs @ incoming.T > 0).swapaxes(-1, -2) @ bits).reshape(-1, 32)
    group = np.repeat(np.arange(groups), seeds)
    batch = (group[:, None]*arms + np.arange(arms)).reshape(-1)
    y = (targets @ bits).reshape(-1)[batch]
    initial = rng.integers(2**18, size=trials)
    state = np.repeat(initial, arms)
    idx = np.arange(len(state))

    def loss(params, rows):
        def vote(k):
            code = params >> (6*k)
            act = hidden[batch[rows], code & 31]
            return np.where(code & 32, act, ((1 << n)-1) ^ act)
        a, b, c = vote(0), vote(1), vote(2)
        return COUNT[((a & b) | (b & c) | (a & c)) ^ y[rows]].astype(np.int16)

    cost = loss(state, idx)
    best, err = state.copy(), cost.copy()
    steps = np.zeros(len(state), dtype=np.int16)
    for step in range(1, MAX_STEPS+1):
        # Shared random proposals and uniforms for each triplet, even after
        # one of the three models reaches zero errors.
        idx = idx[err[idx] > 0]
        if not len(idx):
            break
        slot = idx // arms
        new = state[idx] ^ (1 << rng.integers(18, size=trials)[slot])
        new_cost = loss(new, idx)
        temp = 0.08 ** (((step-1) % 256) / 255)
        take = (new_cost-cost[idx]) <= -temp*np.log1p(-rng.random(trials)[slot])
        state[idx[take]] = new[take]
        cost[idx[take]] = new_cost[take]
        better = cost[idx] < err[idx]
        j = idx[better]
        best[j], err[j], steps[j] = state[j], cost[j], step
    shape = (groups, seeds, arms)
    weights = (((best[:, None] >> np.arange(18)) & 1)*2-1).astype(np.int8)
    return dict(initial=initial.reshape(groups, seeds), weights=weights.reshape(*shape, 18),
                errors=err.reshape(shape), best_step=steps.reshape(shape))


def score(tasks, result, functions):
    pred = forward(result['weights']).reshape(result['errors'].shape)
    m, a, b, common, key = np.array(tasks).T[:, :, None]
    train_mask = np.stack([m | (1 << common), m | (1 << key), m | (1 << key)], axis=-1)
    truth = np.stack([a, a, b], axis=-1)
    errors = COUNT[(pred ^ truth) & train_mask]
    assert np.array_equal(errors, result['errors'])
    assert np.isin(pred, functions).all()
    red, one, zero = pred.transpose(2, 0, 1)
    fit = errors == 0
    both = fit[..., 1] & fit[..., 2]
    held = (a ^ b) ^ (1 << key)
    assert (COUNT[held] == 5).all() and not (held[..., None] & train_mask).any()
    right = (((one ^ a) | (zero ^ b)) & held) == 0
    flip = ((one ^ zero) & held) == held
    red_a, red_b = red == a, red == b
    assert np.array_equal(red_a | red_b, fit[..., 0])
    assert np.array_equal(one == a, fit[..., 1]) and np.array_equal(zero == b, fit[..., 2])
    assert (right & flip)[both].all()
    assert np.all((one ^ zero)[both] == np.broadcast_to(a ^ b, both.shape)[both])
    result.update(predictions=pred, five_correct=right, all_flipped=flip)
    return dict(trials=both.size, fits=fit.sum((0, 1)).tolist(),
                redundant_a=int(red_a.sum()), redundant_b=int(red_b.sum()),
                split_tasks=int((red_a.any(1) & red_b.any(1)).sum()),
                paired_fit=int(both.sum()), paired_fit_five=int((both & right).sum()),
                paired_five_all=int(right.sum()), any_five_flip=int(flip.sum()),
                median_solve_steps=[float(np.median(s[ok])) for s,ok in
                                    zip(result['best_step'].T, fit.T)])


def main():
    info, functions = census()
    print('Function counts', info['prefix'], flush=True)
    rng = np.random.default_rng(info['seed_fit'])
    OUT.mkdir(exist_ok=True, parents=True)
    for name, tasks, seeds in [('example', info['tasks'][:1], 1024),
                               ('sample', info['tasks'][1:], 32)]:
        x, y = observations(tasks)
        result = train(x, y, seeds, rng)
        info[name] = score(tasks, result, functions)
        print(name, info[name], flush=True)
        np.savez_compressed(OUT / (name+'.npz'), **result)
    (OUT / 'results.json').write_text(json.dumps(info, indent=2)+'\n', encoding='utf8')


if __name__ == '__main__':
    main()

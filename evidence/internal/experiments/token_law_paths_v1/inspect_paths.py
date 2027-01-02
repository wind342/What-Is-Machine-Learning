"""Whole-segment integration through both native networks, with a separate prefix test."""
import csv
import json
import numpy as np
import torch
from decode import CASES, OUT, HERE, prompts, frozen, name, source


def rows(x, y):
    return np.column_stack([x, np.full(len(x), 2), y[:, :-1]])


def margin(m, ids, z):
    hook = m.embedding.register_forward_hook(lambda layer, args, out: z)
    try:
        logits = m(ids)[:, 16:]
        return logits[..., 1]-logits[..., 0]
    finally:
        hook.remove()


def integrate(m, tokens, n):
    # Move every visible symbol along the same straight path. Each output
    # sees only its own causal prefix, including the model's earlier tokens.
    w = m.embedding.weight
    mid = ((w[0]+w[1])/2).expand_as(w[tokens]).clone()
    mid[:, 16] = w[2]
    d = w[tokens]-mid
    change = margin(m, tokens, mid+d)-margin(m, tokens, mid)
    t, weights = np.polynomial.legendre.leggauss(n)
    ig = w.new_zeros((len(tokens), 16, 32))
    for s in range(0, n, 8):
        a = w.new_tensor((t[s:s+8]+1)/2)
        b = w.new_tensor(weights[s:s+8]/2)
        z = (mid[None]+a[:, None, None, None]*d).flatten(0, 1).requires_grad_()
        diff = margin(m, tokens.repeat(len(a), 1), z)
        for i in range(16):
            g, = torch.autograd.grad(diff[:, i].sum(), z, retain_graph=i<15)
            ig[:, i] += ((g.view(len(a), *d.shape)*b[:, None, None, None]).sum(0)*d).sum(-1)
    assert ig.isfinite().all() and ig[:, :, 16:].triu(1).abs().max() == 0
    return ig.cpu().numpy(), change.cpu().numpy()


def index(x, cols):
    return x[:, cols] @ (1 << np.arange(len(cols)))


def induce(x, y, ranking):
    # Shortest deterministic prefix of the measured ranking. No prescribed
    # arity, operator or fill value. Missing rows abstain.
    for n in range(17):
        cols = list(map(int, ranking[:n]))
        code = index(x, cols)
        lut = dict(zip(code.tolist(), y.tolist()))
        if all(lut[k] == v for k, v in zip(code, y)):
            return dict(columns=cols, table=lut)
    raise AssertionError('inconsistent decision')


def evaluate(x, rules):
    result = []
    for rule in rules:
        lookup = np.full(1 << len(rule['columns']), -1)
        for k, v in rule['table'].items():
            lookup[int(k)] = v
        result.append(lookup[index(x, rule['columns'])])
    return np.stack(result, axis=1)


@torch.inference_mode()
def interventions(m, x, y):
    # The network is held fixed. At all output positions separately
    # read the next choice with an externally supplied alternative history.
    seq = torch.tensor(rows(x, y), device='cuda')
    target = torch.tensor(y, device='cuda')
    outputs = {}
    for tag in ('native', 'flipped', 'other', 'zero', 'one'):
        t = seq.clone()
        if tag == 'flipped':
            t[:, 17:] = torch.where(t[:, 17:] < 2, 1-t[:, 17:], t[:, 17:])
        if tag == 'other':
            t[:, 17:] = seq[torch.tensor(np.random.default_rng(722).permutation(len(seq))), 17:]
        if tag in ('zero', 'one'):
            t[:, 17:] = int(tag == 'one')
        pred = torch.cat([m(u)[:, 16:].argmax(-1) for u in t.split(1024)])
        outputs[tag] = (pred != target).sum(0).tolist()
        assert outputs[tag][0] == 0
    return outputs


def run(case):
    key = name(case)
    x, train = prompts(case)
    y = np.load(OUT / (key+'.npy'))
    ids = np.random.default_rng(719).choice(np.flatnonzero(train), 128, replace=False)
    tokens = torch.tensor(rows(x[ids], y[ids]), device='cuda')
    m = frozen(case)
    stats = {}
    for n in (24, 96):
        ig, delta = integrate(m, tokens, n)
        score = np.abs(ig).mean(0)
        rank = (-score[:, :16]).argsort(1)
        rules = [induce(x[ids], y[ids, j], order) for j, order in enumerate(rank)]
        stats[n] = dict(relative_error=float(np.linalg.norm(ig.sum(2)-delta)/np.linalg.norm(delta)),
                        history_share=float(score[:, 17:].sum()/score.sum()), rules=rules)
        np.savez(OUT / f'{key}_{n}.npz', ig=ig, delta=delta, ids=ids)
    pred = evaluate(x, rules)
    swaps = interventions(m, x, y)
    # Only evaluation has access to the language's correct outcomes.
    with np.load(source(*case).parent / 'language.npz') as d:
        truth = d[case[1]]
    record = dict(case=key, paths=stats, changes=swaps,
                  formula_matches=int((pred==y).all(1).sum()),
                  formula_correct=int((pred==truth).all(1).sum()),
                  exact_coordinates=int((pred==y).all(0).sum()),
                  model_correct=int((y==truth).all(1).sum()),
                  uncovered=int((pred<0).any(1).sum()))
    (OUT / f'{key}_test.json').write_text(json.dumps(record))
    print(key, record['model_correct'], record['formula_matches'], record['exact_coordinates'],
          [len(r['columns']) for r in rules], round(stats[n]['relative_error'], 5),
          round(stats[n]['history_share'], 4), {k:sum(v) for k,v in swaps.items()}, flush=True)


if __name__ == '__main__':
    for c in CASES:
        run(c)

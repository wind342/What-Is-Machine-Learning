"""Matched next-token training. No rule or ring enters the model."""
import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import cross_entropy

from data import X, N, D, data

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.grokking_relational_overlap_v1.model import GrokTransformer
from experiments.ode1_reach2_v1.reach2 import TiedSubwordMultiscalePH

STEPS, BATCH = 5000, 128
SEEDS = (101, 202, 303)


def records(x, y):
    return np.column_stack((x, np.full(len(x), 2), y))


def build(seed, architecture):
    torch.manual_seed(seed)
    if architecture == 'reach2':
        return TiedSubwordMultiscalePH(vocab_size=3, width=160, levels=12, seed=seed)
    assert architecture == 'transformer'
    return GrokTransformer(vocab_size=3, max_context_len=2*N)


def learn(rows, seed, path, resume=None, architecture='transformer'):
    rng = np.random.default_rng(seed)
    model = build(seed, architecture).cuda()
    if resume is not None:
        model.load_state_dict(torch.load(resume, weights_only=True))
        rng = np.random.default_rng(seed+1000)
    steps = STEPS if resume is None else 2*STEPS
    rate = torch.tensor(1e-4, device='cuda')
    opt = torch.optim.AdamW(model.parameters(), lr=rate, betas=(0.9, 0.98),
                            weight_decay=.1, capturable=True, fused=True)
    batches = np.concatenate([rng.permutation(len(rows)) for _ in
                              range(math.ceil(steps*BATCH/len(rows)))])[:steps*BATCH]
    order = torch.tensor(batches.reshape(steps, BATCH), device='cuda')
    table = torch.as_tensor(rows, device='cuda')
    idx = order[0].clone()

    def update():
        opt.zero_grad(set_to_none=True)
        r = table.index_select(0, idx)
        with torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
            logits = model(r[:, :-1])[:, N:]
            loss = cross_entropy(logits.flatten(0, 1), r[:, N+1:].flatten())
        loss.backward()
        opt.step()
        return loss

    history = []
    graph = torch.cuda.CUDAGraph()
    # The first ten updates on this side stream are included in the budget.
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for step in range(1, steps + 1):
            lr = (0.001 if resume is None else 0.0006) * min(step/10, 1)
            if step > steps*4//5:
                lr *= .55 + .45 * math.cos(math.pi * (step-steps*4//5)/(steps//5))
            rate.fill_(lr)
            idx.copy_(order[step-1])
            if step <= 10:
                loss = update()
            else:
                if step == 11:
                    with torch.cuda.graph(graph, stream=stream):
                        loss = update()
                graph.replay()
            if step in (1, 10, 100) or step % 500 == 0:
                history.append([step, lr, loss.item()])
                if step in (500, 2500, 5000):
                    print(path.name, step, history[-1][-1], flush=True)
    torch.cuda.current_stream().wait_stream(stream)
    assert all(s['step'].item() == steps for s in opt.state.values())
    assert np.isfinite(history).all()
    torch.save(model.state_dict(), path.with_suffix('.pt'))
    path.with_suffix('.json').write_text(json.dumps(history))
    return model.eval()


@torch.inference_mode()
def generate(model):
    # The 16 calls see only the input, separator and own previous decisions.
    # A predicted separator counts as a wrong symbol and is fed back unchanged.
    batches = []
    for x in torch.as_tensor(X, device='cuda').split(1024):
        prefix = torch.cat([x, x.new_full((len(x), 1), 2)], 1)
        for _ in range(N):
            pred = model(prefix)[:, -1].argmax(1, keepdim=True)
            prefix = torch.cat([prefix, pred], 1)
        batches.append(prefix[:, N+1:])
    return torch.cat(batches).cpu().numpy().astype(np.uint8)


def main(out, expand=False, resume=None, architecture='transformer'):
    ring, train, targets = data(expand)
    if resume is not None:
        assert expand
        assert json.loads((resume/'meta.json').read_text()).get('architecture','transformer') == architecture
        with np.load(resume/'language.npz') as d:
            assert np.array_equal(d['train'], train) and np.array_equal(d['x'], X)
            assert all(np.array_equal(d[k],targets[k]) for k in ('A','B'))
    out.mkdir(parents=True, exist_ok=False)
    meta = dict(ring=ring.tolist(), seeds=SEEDS, steps=STEPS, batch=BATCH,
                torch=torch.__version__, gpu=torch.cuda.get_device_name())
    if architecture == 'reach2':
        meta.update(architecture=architecture, width=160, levels=12, active_levels=5)
    if expand:
        meta['expand'] = True
    if resume is not None:
        meta.update(parent=resume.name, steps=STEPS*2, total_steps=STEPS*3)
    (out/'meta.json').write_text(json.dumps(meta, indent=2))
    np.savez_compressed(out/'language.npz', x=X.astype('u1'), train=train,
                        **{k: y.astype('u1') for k, y in targets.items()})
    start = time.monotonic()
    with (out/'scores.csv').open('x', newline='') as f:
        w = csv.writer(f)
        w.writerow(['seed','language','train_exact','held_exact','held_tokens',
                    'held_A','held_B','all_exact','invalid_tokens'])
        for seed in SEEDS:
            for key, y in targets.items():
                if expand and key == 'shuffled':
                    continue
                path = out/f'{key}_{seed}'
                ckpt = None if resume is None else resume/f'{key}_{seed}.pt'
                model = learn(records(X[train], y[train]), seed, path, ckpt, architecture)
                pred = generate(model)
                np.save(path.with_suffix('.npy'), pred)
                exact = (pred == y).all(1)
                row = [seed, key, exact[train].sum(), exact[~train].sum(),
                       (pred[~train] == y[~train]).sum(),
                       *((pred[~train] == targets[k][~train]).all(1).sum()
                         for k in ('A','B')), exact.sum(), (pred>1).sum()]
                print('scores', *row, 'elapsed', round(time.monotonic()-start, 2), flush=True)
                w.writerow(row)
                f.flush()


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--expand', action='store_true')
    ap.add_argument('--resume', type=Path)
    ap.add_argument('--architecture', choices=['transformer','reach2'], default='transformer')
    args = ap.parse_args()
    main(args.out, args.expand, args.resume, args.architecture)

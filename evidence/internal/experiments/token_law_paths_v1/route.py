"""Trace the effect of changing answer 15 on answer 16 without changing any weights."""
import json
from itertools import product
import numpy as np
import torch
from decode import CASES, OUT, name, frozen, prompts, source, Integral
from inspect_paths import rows


@torch.inference_mode()
def routes(case):
    key = name(case)
    x, train = prompts(case)
    y = np.load(OUT / (key+'.npy'))
    seq = torch.tensor(rows(x, y), device='cuda')
    target = torch.tensor(y[:, -1], device='cuda')
    m = frozen(case)
    op = m.blocks[0].attention
    choices = list(product((0, 1), repeat=4))
    results = []
    for batch in seq.split(1024):
        alt = batch.clone()
        alt[:, -1] = 1-alt[:, -1]
        hidden = [m.embedding(t[:, -1:])+m.position_encoding[-1:] for t in (batch, alt)]
        scores = []
        for residual, q, k, v in choices:
            handles = []
            def patch(index):
                def before(module, args):
                    return (torch.cat([args[0][:, :-1], hidden[index]], dim=1),)
                return before
            for layer, idx in zip((op.wq, op.wk, op.wv), (q, k, v)):
                if idx != residual:
                    handles.append(layer.register_forward_pre_hook(patch(idx)))
            try:
                scores.append(m(alt if residual else batch)[:, -1])
            finally:
                for handle in handles:
                    handle.remove()
        results.append(torch.stack(scores, 1))
    logits = torch.cat(results)
    changed = (logits.argmax(-1) != target[:, None]).cpu().numpy()
    assert not changed[:, 0].any()
    previous = json.loads((OUT / f'{key}_single.json').read_text())[-1]
    assert previous['history']==15 and int(changed[:, -1].sum()) == previous['changed']
    records = []
    for i, bits in enumerate(choices):
        label = ''.join(k for k, flag in zip('RQKV', bits) if flag) or 'none'
        records.append(dict(case=key, switched=label, changed=int(changed[:, i].sum()),
                            held=int(changed[~train, i].sum()),
                            same_as_full=int((changed[:, i]==changed[:, -1]).sum()),
                            matches_full_decision=int((logits[:, i].argmax(-1)==logits[:, -1].argmax(-1)).sum())))
    (OUT / f'{key}_route.json').write_text(json.dumps(records))
    print(key, [(r['switched'], r['changed']) for r in records], flush=True)


@torch.inference_mode()
def precision():
    out = []
    for case in CASES:
        key = name(case)
        x, _ = prompts(case)
        y = np.load(OUT / (key+'.npy'))
        archived = np.load(source(*case).with_suffix('.npy'))
        indices = np.where((y != archived).any(1))[0]
        if not len(indices):
            continue
        m = frozen(case).double()
        ids = torch.tensor(rows(x[indices], y[indices]), device='cuda')
        scores = m(ids)[:, 16:]
        integ = Integral(m, 0).decode(ids[:, :16])
        torch.testing.assert_close(scores, integ, atol=1e-7, rtol=1e-8)
        assert np.array_equal(scores.argmax(-1).cpu().numpy(), y[indices])
        for k, i in enumerate(indices):
            j = int(np.flatnonzero(y[i]!=archived[i])[0])
            top = scores[k, j].topk(2).values
            out.append(dict(case=key, prompt=int(i), first=j+1, gap=float(top[0]-top[1]),
                            score_error=float((scores[k]-integ[k]).abs().max())))
    (OUT / 'precision.json').write_text(json.dumps(out))
    print(out, flush=True)


if __name__ == '__main__':
    precision()
    for seed in (101, 202):
        routes(('transformer', 'B', seed))

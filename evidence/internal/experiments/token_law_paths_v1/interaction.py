"""After extraction, intervene on hidden states across a recovered two-input table."""
import json
import numpy as np
import torch
from torch.nn import functional as F
from decode import CASES, OUT, prompts, frozen, name
from inspect_paths import rows


def simplify(rule):
    """Drop coordinates that never affect a fully observed local table."""
    cols = rule['columns']
    if len(rule['table']) != (1 << len(cols)):
        return rule
    y = np.array([rule['table'][str(i)] for i in range(1 << len(cols))])
    ids = np.arange(len(y))
    active = [i for i in range(len(cols)) if (y != y[ids ^ (1 << i)]).any()]
    keep = [cols[i] for i in active]
    keys = ((ids[:, None] >> np.asarray(active, dtype=int)) & 1) @ (1 << np.arange(len(active)))
    return dict(columns=keep, table={str(k): int(v) for k, v in zip(keys, y)})


def stages(m):
    if hasattr(m, 'cells'):
        def paired(c, d):
            def update(x):
                y = c(x[:, d:], x[:, :-d])
                return torch.cat((x[:, :d], y), 1)
            return update
        return [(f'pfh{i+1}', paired(c, 1 << i)) for i, c in enumerate(m.cells[:5])]
    ops = []
    for i, b in enumerate(m.blocks):
        ops.extend([
            (f'attn{i+1}', lambda x, b=b: b.attention_norm(x+b.attention(x, m.causal_mask))),
            (f'ffn{i+1}', lambda x, b=b: b.ffn_norm(x+b.ffn(x)))])
    return ops


def start(m, seq):
    z = m.embedding(seq)
    return z if hasattr(m, 'cells') else z + m.position_encoding[:seq.shape[1]]


def read(m, z):
    if hasattr(m, 'cells'):
        return F.linear(z[:, -1], m.embedding.weight, m.output_bias)
    return m.output(z[:, -1])


def finish(m, z, ops):
    for _, fn in ops:
        z = fn(z)
    return read(m, z)


@torch.inference_mode()
def probe(case):
    key = name(case)
    res = json.loads((OUT / f'{key}_test.json').read_text())
    m = frozen(case)
    x, train = prompts(case)
    y = np.load(OUT / (key+'.npy'))
    held = np.random.default_rng(721).choice(np.flatnonzero(~train), 128, replace=False)
    seq = rows(x[held], y[held])
    tables = res['paths']['96']['rules']
    ops = stages(m)
    records = []
    for j, original in enumerate(tables):
        rule = simplify(original)
        if len(rule['columns']) != 2 or len(rule['table']) != 4:
            continue
        # All previous tokens are kept identical across the four conditions.
        corners = np.repeat(seq[:, None, :17+j], 4, axis=1)
        corners[:, :, rule['columns']] = [[0, 0], [1, 0], [0, 1], [1, 1]]
        ids = torch.from_numpy(corners.reshape(-1, 17+j)).cuda()
        z = start(m, ids)
        direct = m(ids)[:, -1]
        native = direct.argmax(-1)
        observed = torch.tensor(y[held, j], device='cuda')
        locations = (x[held][:, rule['columns']] @ np.array([1, 2]))
        assert torch.equal(native.view(-1, 4)[np.arange(len(held)), locations], observed)
        target = torch.tensor([rule['table'][str(i)] for i in range(4)], device='cuda').repeat(len(held))
        for k, (tag, fn) in enumerate(ops):
            z = fn(z)
            a = z.view(len(held), 4, *z.shape[1:])
            # Balanced two-factor decomposition in the original hidden coordinates.
            avg = a.mean(1, keepdim=True)
            sign = a.new_tensor([1, -1, -1, 1])[None, :, None, None]
            joint = sign*(sign*a).mean(1, keepdim=True)
            ratio = joint.square().sum()/(a-avg).square().sum()
            variants = torch.cat([(a-joint).flatten(0, 1), (avg+joint).flatten(0, 1)])
            remove, keep = finish(m, variants, ops[k+1:]).argmax(-1).chunk(2)
            records.append(dict(case=key, bit=j+1, cut=tag, n=len(ids),
                                raw=int((native==target).sum()), remove=int((remove==target).sum()),
                                keep=int((keep==target).sum()), changed=int((native!=remove).sum()),
                                joint_share=float(ratio)))
        torch.testing.assert_close(read(m, z), direct, atol=0.001, rtol=0.0001)
    return records


if __name__ == '__main__':
    for c in CASES:
        records = probe(c)
        (OUT / f'{name(c)}_reduced.json').write_text(json.dumps(records))
        print(name(c), len(records), flush=True)

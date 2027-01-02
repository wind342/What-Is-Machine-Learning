"""Exhaustive first-symbol interventions at the separator position only."""
import csv
import hashlib
import json
import numpy as np
import torch
from decode import HERE, frozen, name, prompts, source


@torch.inference_mode()
def measure(case):
    key = name(case)
    record = json.loads((HERE / 'equations.json').read_text())[key]
    with (HERE / 'summary.csv').open() as f:
        sha = next(r['sha256'] for r in csv.DictReader(f) if r['case']==key)
    assert hashlib.sha256(source(*case).read_bytes()).hexdigest() == sha
    x, _ = prompts(case)
    rule = record['rules'][0]
    cols = rule['columns']
    assert len(cols)==2
    corners = np.repeat(x[(x[:, cols]==0).all(1), None, :], 4, 1)
    corners[:, :, cols] = [[0,0], [1,0], [0,1], [1,1]]
    xx = corners.reshape(-1, 16)
    row = xx @ (1 << np.arange(16))
    assert np.array_equal(np.sort(row), np.arange(65536)) and np.array_equal(x[row], xx)
    ids = torch.tensor(np.column_stack([xx, np.full(len(xx), 2)]), device='cuda')
    labels = torch.tensor([rule['table'][str(i)] for i in range(4)], device='cuda').repeat(len(xx)//4)
    m = frozen(case)
    if hasattr(m, 'cells'):
        last = m.cells[4]
        cuts = [('projection', last.p), ('separator1', last.f[0]), ('separator2', last.f[1])]
    else:
        cuts = [('attention1', m.blocks[0].attention_norm), ('block1', m.blocks[0]),
                ('attention2', m.blocks[1].attention_norm)]
    baseline = torch.cat([m(b)[:, -1].argmax(-1) for b in ids.split(1024)])
    assert torch.equal(baseline, labels)
    for cut, module in cuts:
        def patch(layer, args, z):
            # Each quartet has identical background, no answer tokens.
            h = z[:, -1].reshape(-1, 4, z.shape[-1])
            mean = h.mean(1, keepdim=True)
            sign = h.new_tensor([1,-1,-1,1])[None, :, None]
            delta = sign * (h*sign).mean(1, keepdim=True)
            changed = {'remove': h-delta, 'retain': mean+delta, 'reverse': h-2*delta}[mode]
            y = z.clone()
            y[:, -1] = changed.flatten(0, 1)
            return y

        result = dict(case=key, cut=cut, total=len(xx))
        for mode in ('remove', 'retain', 'reverse'):
            handle = module.register_forward_hook(patch)
            try:
                choice = torch.cat([m(b)[:, -1].argmax(-1) for b in ids.split(1024)])
            finally:
                handle.remove()
            result[mode] = int((choice==labels).sum())
            result[mode+'_opposite'] = int((choice==1-labels).sum())
            result[mode+'_invalid'] = int((choice==2).sum())
        yield result


if __name__=='__main__':
    results = []
    for arch in ('reach2', 'transformer'):
        for seed in (101,202):
            for row in measure((arch, 'B', seed)):
                print(row, flush=True)
                results.append(row)
    dest = HERE/'first_symbol.csv'
    if dest.exists():
        with dest.open(newline='') as f:
            recorded = list(csv.DictReader(f))
        if recorded != [{k:str(v) for k,v in row.items()} for row in results]:
            raise ValueError('Rerun differs from the frozen record')
        print('All first-symbol interventions match the record.')
    else:
        with dest.open('x', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(results[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(results)

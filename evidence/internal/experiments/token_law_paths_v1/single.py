"""Exhaustive one-symbol interventions in matched exact B runs."""
import json
import numpy as np
import torch
from decode import CASES, OUT, name, frozen, prompts
from inspect_paths import rows


@torch.inference_mode()
def sweep(case):
    key = name(case)
    x, train = prompts(case)
    y = np.load(OUT / (key+'.npy'))
    seq = torch.tensor(rows(x, y), device='cuda')
    target = torch.tensor(y, device='cuda')
    m = frozen(case)
    records = []
    for i in range(15):
        alt = seq.clone()
        alt[:, 17+i] = 1-alt[:, 17+i]
        pred = torch.cat([m(batch)[:, 16:].argmax(-1) for batch in alt.split(1024)])
        diff = (pred!=target).cpu().numpy()
        assert not diff[:, :i+1].any()
        for j in range(i+1, 16):
            changed = diff[:, j]
            records.append(dict(case=key, history=i+1, decision=j+1,
                                changed=int(changed.sum()), held=int(changed[~train].sum()),
                                at_zero=int(changed[y[:, i]==0].sum()),
                                same=int(changed[y[:, i]==y[:, j]].sum())))
    (OUT / f'{key}_single.json').write_text(json.dumps(records))
    print(key, sum(r['changed'] for r in records), max(records, key=lambda r:r['changed']), flush=True)


if __name__ == '__main__':
    for c in CASES:
        if c[1]=='B' and c[2] in (101, 202):
            sweep(c)

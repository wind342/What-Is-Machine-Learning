"""Search for exact discrete task functions, with no labels on scratch tokens."""
from pathlib import Path
import sys
import math
import json
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from experiments.scratchpad_final_only_v1 import train as old

OUT = ROOT / 'output' / HERE.name
START = old.OUT / 'continued'
LIMIT = 768
INTERVAL = 16


def rate(step):
    e = step / old.STEPS
    frac = min(1., max(0., (e - 448) / (LIMIT - 448)))
    return min(1., step / 32) * (1e-6 + .000349 * (1 + math.cos(math.pi * frac)) / 2)


def resume(seed, x, y):
    dest = OUT / str(seed)
    dest.mkdir()
    src = START / f'transformer_{seed}_free'
    model = old.make('transformer', seed)
    model.load_state_dict(torch.load(src/'192.pt', map_location='cuda', weights_only=True))
    packed = old.pack(x,'free')
    orders = [old.balanced_order(y.cpu().numpy(), seed+10000*i) for i in range(1,5)]
    order = torch.tensor(np.concatenate(orders),device='cuda').view(-1,128)
    rates = torch.tensor([rate(i+1) for i in range(len(order))],device='cuda')
    cur = rates[0].clone()
    adam = torch.optim.Adam(model.parameters(),lr=cur,betas=(.9,.98),weight_decay=0.,
                            capturable=True,fused=True)
    buf = torch.empty_like(order[0])
    graph = torch.cuda.CUDAGraph()

    def update():
        adam.zero_grad(set_to_none=True)
        loss = old.objective(model,packed.index_select(0,buf),y.index_select(0,buf),'free')
        loss.backward()
        adam.step()

    exact = 0
    for ep in range(LIMIT+1):
        if ep:
            for k in range((ep-1)*old.STEPS,ep*old.STEPS):
                buf.copy_(order[k])
                cur.copy_(rates[k])
                if ep==1:
                    update()
                else:
                    if k==old.STEPS:
                        adam.zero_grad(set_to_none=True)
                        with torch.cuda.graph(graph):
                            update()
                    graph.replay()
        if ep%INTERVAL:
            continue
        if ep:
            assert int(adam.state[model.embedding.weight]['step'])==ep*old.STEPS
        data,r = old.measure(model,x,y,'free')
        if not ep:
            with np.load(src/'192.npz') as prior:
                for key in data:
                    assert np.array_equal(data[key].argmax(-1),prior[key].argmax(-1))
        r.update(seed=seed,epoch=384+ep,updates=(384+ep)*old.STEPS,rate=rate(ep*old.STEPS))
        with (dest/'steps.jsonl').open('a') as f:
            print(json.dumps(r),file=f)
        np.savez_compressed(dest/f'{384+ep}.npz',**data)
        exact = exact+1 if r['ok']==old.N else 0
        if exact or ep%64==0 or ep==LIMIT:
            print(seed,384+ep,r['ok'],round(r['nll'],6),r['writes'],flush=True)
        if exact>=2 or ep==LIMIT:
            torch.save(model.state_dict(),dest/'end.pt')
            return


if __name__=='__main__':
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cudnn.allow_tf32=False
    print(torch.__version__,torch.cuda.get_device_name())
    x,y=old.dataset()
    with np.load(START/'data.npz') as original:
        assert np.array_equal(x.cpu().numpy(),original['x'])
        assert np.array_equal(y.cpu().numpy(),original['y'])
    OUT.mkdir(exist_ok=False)
    for seed in old.SEEDS:
        resume(seed,x,y)

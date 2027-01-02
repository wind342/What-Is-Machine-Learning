"""Separate extension. Keep the final-only marginal objective and all prompts."""
from continue_fit import OUT,old
import json
import torch
import numpy as np
import sys


def run(seed):
    assert seed in (101,102,103)
    root=OUT/str(seed)
    record=json.loads((root/'steps.jsonl').read_text().splitlines()[-1])
    model=old.make('transformer',seed)
    model.load_state_dict(torch.load(root/'end.pt',map_location='cuda',weights_only=True))
    x,y=old.dataset()
    prompts=old.pack(x,'free')
    data,initial=old.measure(model,x,y,'free')
    with np.load(root/f"{record['epoch']}.npz") as prior:
        assert all(np.array_equal(data[key].argmax(-1),prior[key].argmax(-1)) for key in data)
    out=root/'refine'
    out.mkdir()
    opt=torch.optim.LBFGS(model.parameters(),lr=1.,max_iter=16,history_size=16,
                          tolerance_grad=1e-9,tolerance_change=1e-11,line_search_fn='strong_wolfe')
    calls=0
    def closure():
        nonlocal calls
        calls+=1
        opt.zero_grad(set_to_none=True)
        value=0.
        for r,t in zip(prompts.chunk(6),y.chunk(6)):
            loss=old.objective(model,r,t,'free')/6
            loss.backward()
            value=value+loss.detach()
        return value
    exact=0
    for k in range(41):
        if k:
            opt.step(closure)
        data,stats=old.measure(model,x,y,'free')
        exact=exact+1 if stats['ok']==len(y) else 0
        nit=opt.state[next(model.parameters())].get('n_iter',0)
        stats.update(seed=seed,block=k,iterations=nit,calls=calls)
        with (out/'steps.jsonl').open('a') as f:
            print(json.dumps(stats),file=f)
        np.savez_compressed(out/f'{k}.npz',**data)
        print(seed,k,nit,calls,stats['ok'],round(stats['nll'],7),flush=True)
        if exact>=2 or k==40:
            torch.save(model.state_dict(),out/'end.pt')
            return


if __name__=='__main__':
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cudnn.allow_tf32=False
    for arg in sys.argv[1:]:
        run(int(arg))

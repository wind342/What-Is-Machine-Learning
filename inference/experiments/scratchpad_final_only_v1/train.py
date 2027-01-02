"""Independent final-answer-only fits. The optimizer sees only raw prompts and y."""
import argparse
import itertools
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT))
from experiments.ode1_reach2_v1.reach2 import TiedSubwordMultiscalePH
from experiments.grokking_relational_overlap_v1.model import GrokTransformer

OUT=ROOT/'output'/HERE.name
N,V,D,S,B=2304,7,4,5,6
STEPS=18
SNAPS=(0,1,2,4,8,16,32,48,64,80,96,112,128,144,160,176,192)
SEEDS=(101,102,103)
ARCHS=('reach2','transformer')
ROUTES=('free','direct','blank')


def dataset():
    p=list(itertools.permutations(range(4)))
    rows=[(f+g+(q,),g[f[q]]) for f,g,q in itertools.product(p,p,range(4))]
    x,y=zip(*rows)
    return torch.tensor(x,device='cuda'),torch.tensor(y,device='cuda')


def make(arch,seed):
    torch.manual_seed(seed)
    if arch=='reach2':
        m=TiedSubwordMultiscalePH(vocab_size=V,width=160,levels=12,seed=seed)
    else:
        assert arch=='transformer'
        m=GrokTransformer(vocab_size=V,max_context_len=11)
    return m.cuda()


def ext(x,t):
    if isinstance(t,int):
        t=x.new_full((len(x),),t)
    return torch.cat([x,t[:,None]],1)


def pack(x,route):
    if route=='direct':
        return ext(x,D)
    if route=='blank':
        return ext(ext(x,S),B)
    assert route=='free'
    pre=ext(x,S)[:,None,:].expand(-1,V,-1)
    return torch.cat([pre,torch.arange(V,device=x.device)[None,:,None].expand(len(x),-1,1)],-1)


def objective(m,rows,y,route):
    if route!='free':
        return F.cross_entropy(m(rows)[:,-1],y)
    # All seven continuations share a causal prefix. Read its logits once.
    logits=m(rows.flatten(0,1)).view(len(y),V,11,V)
    log_write=logits[:,0,9].log_softmax(-1)
    log_answer=logits[:,:,10].log_softmax(-1).gather(2,y[:,None,None].expand(-1,V,1)).squeeze(-1)
    return -torch.logsumexp(log_write+log_answer,dim=1).mean()


def lr(step):
    if step<=32:
        return .001*step/32
    if step<=128*STEPS:
        return .001
    phase=(step-128*STEPS)/(64*STEPS)
    return .00001+.00099*(1+math.cos(math.pi*phase))/2


@torch.no_grad()
def measure(m,x,y,route):
    m.eval()
    if route=='free':
        prefix=ext(x,S)
        w=m(prefix)[:,-1]
        t=w.argmax(1)
        # The main score comes from an actual discrete rollout, never the mixture.
        ans=m(ext(prefix,t))[:,-1]
        cond=torch.stack([m(ext(prefix,i))[:,-1] for i in range(V)],1)
        assert torch.equal(cond.argmax(-1).gather(1,t[:,None]).flatten(),ans.argmax(-1))
        mix=(w.log_softmax(1)[:,:,None]+cond.log_softmax(2)).logsumexp(1)
        result=dict(w=w,cond=cond)
        stats=dict(mix_ok=int((mix.argmax(1)==y).sum()),
                   best_const=int((cond.argmax(2)==y[:,None]).sum(0).max()),
                   writes=t.bincount(minlength=V).tolist(),nll=F.nll_loss(mix,y).item())
    else:
        ans=m(pack(x,route))[:,-1]
        result={}
        stats=dict(nll=F.cross_entropy(ans,y).item())
    assert math.isfinite(stats['nll']) and torch.isfinite(ans).all()
    result['ans']=ans
    stats['ok']=int((ans.argmax(1)==y).sum())
    m.train()
    return {k:v.cpu().numpy() for k,v in result.items()},stats


def preflight():
    x,y=dataset()
    assert x.shape==(N,9) and torch.equal(y.bincount(),y.new_full((4,),576))
    prev=ROOT/'output/scratchpad_composition_v1/audit/inputs.npz'
    if prev.is_file():
        with np.load(prev) as check:
            for k,v in [('x',x),('y',y)]:
                assert np.array_equal(v.cpu().numpy(),check[k])
    assert x[1289].tolist()==[2,0,3,1,1,3,0,2,1] and y[1289]==1
    a,b=x[::37],y[::37]
    for arch in ARCHS:
        m=make(arch,101)
        p=pack(a,'free')
        assert torch.equal(p[:,:,10],torch.arange(V,device=a.device)[None,:].expand(len(a),-1))
        loss=objective(m,p,b,'free')
        w=m(ext(a,S))[:,-1].softmax(-1)
        probs=torch.stack([m(ext(ext(a,S),i))[:,-1].softmax(-1) for i in range(V)],1)
        ref=-((w[:,:,None]*probs).sum(1).gather(1,b[:,None])).log().mean()
        torch.testing.assert_close(loss,ref,atol=2e-6,rtol=2e-6)
        def grads(z):
            return torch.cat([g.flatten() for g in torch.autograd.grad(z,list(m.parameters()),allow_unused=True) if g is not None])
        ga,gb=grads(loss),grads(ref)
        delta=float((ga-gb).norm()/gb.norm())
        assert delta<1e-4
        print(arch,'exact mixture',float(loss.detach()),'gradient relative discrepancy',delta)
    print('sample',x[1289].tolist(),'only label',int(y[1289]))


def balanced_order(y,seed):
    # Reorder examples using the supervised final labels only. Every row once per epoch.
    rng=np.random.default_rng(seed+192)
    classes=[np.flatnonzero(y==i) for i in range(4)]
    order=[]
    for _ in range(192):
        chunks=np.column_stack([rng.permutation(c).reshape(STEPS,32) for c in classes])
        rng.permuted(chunks,axis=1,out=chunks)
        order.append(chunks.ravel())
    a=np.stack(order)
    assert (np.sort(a,axis=1)==np.arange(N)).all()
    assert all(((y[a].reshape(-1,128)==i).sum(1)==32).all() for i in range(4))
    return a


def run(folder,arch,seed,route,x,y,resume=None):
    dst=folder/f'{arch}_{seed}_{route}'
    dst.mkdir()
    m=make(arch,seed)
    if resume:
        m.load_state_dict(torch.load(resume/dst.name/'192.pt',weights_only=True,map_location='cuda'))
    packed=pack(x,route)
    rng=np.random.default_rng(seed)
    order=(balanced_order(y.cpu().numpy(),seed) if resume else
           np.array([rng.permutation(N) for epoch in range(192)]))
    idx=torch.as_tensor(order,device=x.device).view(-1,128)
    scale=.35 if resume else 1.
    rate=torch.tensor([scale*lr(i+1) for i in range(len(idx))],device='cuda')
    step_rate=rate[0].clone()
    opt=torch.optim.Adam(m.parameters(),lr=step_rate,betas=(.9,.98),weight_decay=0.,fused=True,capturable=True)
    buf=torch.empty(128,dtype=torch.long,device=x.device)
    def update():
        opt.zero_grad(set_to_none=True)
        loss=objective(m,packed.index_select(0,buf),y.index_select(0,buf),route)
        loss.backward()
        opt.step()
    graph=torch.cuda.CUDAGraph()
    spent=0.
    for ep in range(193):
        if ep:
            start=time.perf_counter()
            for k in range((ep-1)*STEPS,ep*STEPS):
                buf.copy_(idx[k])
                step_rate.copy_(rate[k])
                if k<STEPS:
                    update()
                else:
                    if k==STEPS:
                        opt.zero_grad(set_to_none=True)
                        with torch.cuda.graph(graph):
                            update()
                    graph.replay()
            torch.cuda.synchronize()
            assert int(opt.state[m.embedding.weight]['step'])==ep*STEPS
            spent+=time.perf_counter()-start
        if ep in SNAPS:
            arrays,stats=measure(m,x,y,route)
            np.savez_compressed(dst/f'{ep}.npz',**arrays)
            if ep in (0,16,64,128,192):
                torch.save(m.state_dict(),dst/f'{ep}.pt')
            stats.update(arch=arch,seed=seed,route=route,epoch=ep,updates=ep*STEPS,
                         seconds=spent,lr=scale*lr(ep*STEPS))
            with (dst/'log.jsonl').open('a') as f:
                print(json.dumps(stats),file=f)
            if ep in (16,64,128,192):
                print(dst.name,ep,stats['ok'],round(stats['nll'],5),stats.get('best_const',''),
                      stats.get('writes',''),round(spent,2),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--preflight',action='store_true')
    ap.add_argument('--resume',type=Path,help='parent of the 18 epoch-192 checkpoints')
    ap.add_argument('--out',type=Path,default=OUT)
    args=ap.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cudnn.allow_tf32=False
    assert torch.cuda.is_available()
    print(torch.__version__,torch.cuda.get_device_name(),flush=True)
    if args.preflight:
        preflight()
    else:
        args.out.mkdir(parents=True,exist_ok=False)
        x,y=dataset()
        np.savez(args.out/'data.npz',x=x.cpu().numpy(),y=y.cpu().numpy())
        for seed in SEEDS:
            for arch in ARCHS:
                for route in ROUTES:
                    run(args.out,arch,seed,route,x,y,args.resume)

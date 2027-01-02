"""Frozen-policy enumeration, causal state exchange and independent probe folds."""
import argparse
import csv
import itertools
import json
import random

import numpy as np
import torch
import torch.nn.functional as F

from train import (ARCHS, SEEDS, EPOCHS, B, D, S, N, PERMS, QUESTIONS, OUT,
                   Path, data, model, setup, append)

SUFFIX = [s for l in range(3) for s in itertools.product(range(7), repeat=l)]


def save_table(path, records):
    with path.open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)


def permutation_swap(f,q,v):
    a=list(f)
    k=a.index(v)
    a[k],a[q]=a[q],a[k]
    return tuple(a)


def indices():
    perm=PERMS.copy()
    other=PERMS.copy()
    rng=random.Random(25)
    rng.shuffle(perm)
    rng.shuffle(other)
    pool=QUESTIONS.copy()
    random.Random(26).shuffle(pool)
    lookup={x:i for i,x in enumerate(QUESTIONS)}
    rows=[]
    for f,g,q in QUESTIONS:
        z=f[q]
        for fp,gp,qp in pool:
            v=fp[qp]
            if (f!=fp and g!=gp and q!=qp and z!=v and
                    len({g[v],g[z],gp[v]})==3):
                break
        else:
            raise AssertionError('missing donor')
        rows.append([perm.index(f)//6,other.index(g)//6,lookup[fp,gp,qp],
                     lookup[permutation_swap(fp,qp,z),gp,qp],g[v]]+
                    [lookup[permutation_swap(f,q,t),g,q] for t in range(4)])
    a,b,don,ctrl,goal,*twins=torch.tensor(rows,device='cuda').T
    train,test=[],[]
    for i,j in itertools.product(range(4),repeat=2):
        train.append(torch.where((a!=i)&(b!=j))[0])
        test.append(torch.where((a==i)&(b==j))[0])
    tr,te=torch.stack(train),torch.stack(test)
    assert tr.shape==(16,1296) and te.shape==(16,144)
    assert torch.equal(te.flatten().sort().values,torch.arange(N,device='cuda'))
    return don,ctrl,goal,torch.stack(twins,1),tr,te


def probe(h,z,y,tr,te):
    # All 16 disjoint-table folds, separate centering and intercept for each fit.
    t=F.one_hot(torch.stack((z,y),1),4).flatten(1).double()
    a=h.double()[tr]
    b=t[tr]
    center=a.mean(1,keepdim=True)
    base=b.mean(1,keepdim=True)
    a=a-center
    gram=a.mT@a+torch.eye(a.size(2),device=h.device,dtype=a.dtype)
    w=torch.cholesky_solve(a.mT@(b-base),torch.linalg.cholesky(gram))
    logits=(h.double()[te]-center)@w+base
    return logits.view(16,144,2,4).argmax(-1).flatten(0,1)[te.flatten().argsort()]


def direct_states(net,arch,x):
    # Observe the input to the next block, after Reach2's validity mask.
    # At D all active levels are valid, so its block output equals that input.
    blocks=net.cells[:4] if arch=='reach2' else net.blocks
    hs=[]
    def observe(mod,inp,out):
        hs.append(out[:,-1].clone())
    handles=[block.register_forward_hook(observe) for block in blocks]
    try:
        base=net(x)[:,-1]
    finally:
        for h in handles:
            h.remove()
    assert len(hs)==len(blocks)
    return blocks,hs,base


def patched(net,x,block,repl):
    def replace(mod,inp,out):
        s=out.clone()
        s[:,-1]=repl
        return s
    handle=block.register_forward_hook(replace)
    try:
        return net(x)[:,-1]
    finally:
        handle.remove()


def elapsed(net,a,b):
    def route(i):
        if i==0:
            return net(a)[:,-1].argmax(-1)
        t=net(b)[:,-1].argmax(-1)
        return net(append(b,B if i==1 else t))[:,-1].argmax(-1)
    for i in range(3):
        route(i)
    events=[]
    for i in [0,1,2,2,0,1,1,2,0]:
        u,v=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        u.record()
        route(i)
        v.record()
        events.append((i,u,v))
    torch.cuda.synchronize()
    return {name+'_ms':float(np.median([u.elapsed_time(v) for i,u,v in events if i==k]))
            for k,name in enumerate(('D','P','C'))}


def array(t):
    return t.cpu().numpy()


def count(t):
    return int(t.sum().item())


@torch.inference_mode()
def audit(net,arch,xyz,ids,base,dst,tables):
    x,z,y=xyz
    don,ctrl,goal,twins,tr,te=ids
    row=torch.arange(N,device='cuda')
    a,b=append(x,D),append(x,S)
    tick=elapsed(net,a,b)
    h=torch.stack([net(append(x,*s))[:,-1] for s in SUFFIX])
    assert torch.isfinite(h).all()
    ties=(h==h.amax(-1,keepdim=True)).sum(-1)>1
    tokens=h.argmax(-1)
    def tok(*s):
        return tokens[SUFFIX.index(s)]
    d,p,w=tok(D),tok(S,B),tok(S)
    c_logits=net(append(b,w))[:,-1]
    c=c_logits.argmax(-1)
    assert torch.equal(c,torch.stack([tok(S,t) for t in range(7)],1)[row,w])
    v=torch.stack([tok(S,t) for t in range(4)],1)
    g=x[:,4:8]
    natural=(w==z)&(c==y)
    assert torch.equal(y[twins],g)
    assert torch.equal(z[twins],torch.arange(4,device='cuda').expand(N,-1))
    assert torch.equal(z[ctrl],z) and torch.equal(g[row,z[don]],goal)
    assert ((goal!=y)&(y[don]!=y)&(y[don]!=goal)).all()
    correct=dict(D=count(d==y),P=count(p==y),C=count(c==y),Z=count(w==z),
                 trace=count(natural),H=count(v[row,z]==y))
    assert all(base[k]==i for k,i in correct.items())
    tag={k:base[k] for k in ('arch','seed','epoch')}
    hits=(tokens==y).sum(1)
    diff=tokens!=c
    witness=diff.int().argmax(1).masked_fill(~diff.any(1),-1)
    for s,n,delta,first in zip(SUFFIX,hits.tolist(),diff.sum(1).tolist(),witness.tolist()):
        tables['fixed'].append(dict(**tag,suffix=''.join('0123DSB'[i] for i in s) or 'empty',
                              correct=n,differences=delta,witness=first))
    joint=4*(d==y).long()+2*(p==y).long()+(c==y).long()
    counts=torch.bincount(joint,minlength=8).tolist()
    rec={k:m for k,m in base.items() if k!='loss'}
    rec.update({'loss_'+k:t for k,t in zip('DZHP',base['loss'])})
    rec.update(tick,**{f'n{i:03b}':n for i,n in enumerate(counts)},
               best_fixed=int(hits.max()),exact_fixed=count(hits==N),
               same_map=count(~diff.any(1)),invalid_draft=count(w>=4),
               fixed_ties=count(ties),scratch_ties=count((c_logits==c_logits.amax(-1,keepdim=True)).sum(-1)>1))
    tables['scores'].append(rec)
    false=g!=y[:,None]
    assert count(false)==6912
    for name,mask in [('all',false),('trace',false&natural[:,None])]:
        follow=(v==g)&mask
        keep=(v==y[:,None])&mask
        twin_ok=(c[twins]==g)&mask
        tables['draft'].append(dict(**tag,subset=name,n=count(mask),follow=count(follow),
            keep=count(keep),other=count(mask&~(follow|keep)),twin_correct=count(twin_ok),
            follow_and_twin=count(follow&twin_ok),keep_and_twin=count(keep&twin_ok),
            all_four=count((v==g).all(1)&mask.any(1))))
    blocks,states,ref=direct_states(net,arch,a)
    assert torch.equal(ref.argmax(-1),d)
    masks={'all':torch.ones_like(y,dtype=torch.bool),'C_not_D':(c==y)&(d!=y),
           'D_not_C':(d==y)&(c!=y),'C_only':(joint==1)}
    extra={}
    for i,(block,state) in enumerate(zip(blocks,states),1):
        pred=probe(state,z,y,tr,te)
        extra[f'probe{i}']=array(pred).astype('u1')
        for name,mask in masks.items():
            tables['probes'].append(dict(**tag,layer=i,subset=name,n=count(mask),
                read_z=count(mask&(pred[:,0]==z)),read_y=count(mask&(pred[:,1]==y))))
        if i==len(blocks):
            continue
        if base['epoch']==0:
            assert torch.equal(patched(net,a,block,state),ref)
        control=patched(net,a,block,state[ctrl])
        change=patched(net,a,block,state[don])
        extra[f'patch{i}']=array(torch.stack([control,change]))
        m0=control[row,goal]-control[row,y]
        m1=change[row,goal]-change[row,y]
        shift=m1-m0
        new=change.argmax(-1)
        old=control.argmax(-1)
        for name,mask in masks.items():
            tables['patch'].append(dict(**tag,layer=i,subset=name,n=count(mask),
                target=count(mask&(new==goal)),copy=count(mask&(new==y[don])),
                other=count(mask&(new!=goal)&(new!=y[don])),
                control=count(mask&(old==y)),selective=count(mask&(old==y)&(new==goal)),
                moved=count(mask&(shift>0)),cross=count(mask&(m0<0)&(m1>0)),
                reverse=count(mask&(m0>0)&(m1<0)),shift_sum=float(shift[mask].double().sum())))
    np.savez_compressed(dst/(str(base['epoch'])+'.npz'),fixed=array(tokens).astype('u1'),
        draft=array(w).astype('u1'),answer=array(c).astype('u1'),direct=array(ref),
        scratch=array(c_logits),**extra)
    print(*tag.values(),'D P C',base['D'],base['P'],base['C'],'best fixed',rec['best_fixed'],
          'off-draft',tables['draft'][-2]['follow'],flush=True)


def main(out,folder):
    setup()
    xyz=data()
    ids=indices()
    dst=out/folder
    dst.mkdir()
    np.savez_compressed(dst/'inputs.npz',**{k:array(t) for k,t in zip(
        ['x','z','y','don','ctrl','goal','twins','train','test'],xyz+ids)})
    tables={k:[] for k in ['fixed','scores','draft','probes','patch']}
    for seed in SEEDS:
        for arch in ARCHS:
            m=model(arch,seed).eval()
            src=out/f'{arch}_{seed}'
            where=dst/src.name
            where.mkdir()
            runs=[json.loads(line) for line in (src/'training.jsonl').read_text().splitlines()]
            assert tuple(r['epoch'] for r in runs)==EPOCHS
            for r in runs:
                m.load_state_dict(torch.load(src/f"{r['epoch']}.pt",weights_only=True,map_location='cuda'))
                audit(m,arch,xyz,ids,r,where,tables)
            for name,rows in tables.items():
                save_table(dst/(name+'.csv'),rows)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=OUT)
    parser.add_argument('--folder',default='audit')
    args=parser.parse_args()
    main(args.out,args.folder)

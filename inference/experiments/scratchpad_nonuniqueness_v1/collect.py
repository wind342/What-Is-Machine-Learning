"""Collect unmodified discrete responses from both training protocols."""
from pathlib import Path
import json
import numpy as np
import itertools
from verify import HERE,X,Y,N,I,Z,evaluate,table

ROOT = HERE.parents[1]
OUT = ROOT/'output'/HERE.name
JOINT = ROOT/'output/scratchpad_composition_v1/audit'
SUFFIX = [t for m in range(3) for t in itertools.product(range(7),repeat=m)]


def gather():
    with np.load(JOINT/'inputs.npz') as d:
        assert np.array_equal(d['x'],X) and np.array_equal(d['y'],Y)
    with np.load(ROOT/'output/scratchpad_final_only_v1/continued/data.npz') as d:
        assert np.array_equal(d['x'],X) and np.array_equal(d['y'],Y)
    records={'x':X,'y':Y,'keys':[]}

    def append(key,w,h,a):
        assert np.array_equal(h[I,w],a)
        records['keys'].append(key)
        for k,r in (('write',w),('force',h),('answer',a)):
            assert (r>=0).all() and (r<7).all()
            records[key+'_'+k]=r.astype('u1')

    for name,epoch in [('reach2_101',128),('reach2_103',64),('transformer_103',128)]:
        with np.load(JOINT/name/f'{epoch}.npz') as d:
            h=d['fixed'][[SUFFIX.index((5,t)) for t in range(7)]].T
            assert np.array_equal(d['draft'],Z) and np.array_equal(d['answer'],Y)
            append('joint_'+name,d['draft'],h,d['answer'])
    curve,extension=[],[]
    for seed in (101,102,103):
        folder=OUT/str(seed)
        assert (folder/'end.pt').is_file()
        steps=list(map(json.loads,(folder/'steps.jsonl').read_text().splitlines()))
        assert steps[-1]['epoch']==1152 or steps[-1]['ok']==steps[-2]['ok']==N
        for r in steps:
            with np.load(folder/f"{r['epoch']}.npz") as d:
                a=d['ans'].argmax(1)
                w=d['w'].argmax(1)
                h=d['cond'].argmax(2)
                assert np.array_equal(h[I,w],a) and (a==Y).sum()==r['ok']
                assert np.bincount(w,minlength=7).tolist()==r['writes']
                assert r['best_const']==(h==Y[:,None]).sum(0).max()
                curve.append({k:v for k,v in r.items() if k!='writes'})
        append(f'adam_{seed}',w,h,a)
        extra=folder/'refine'
        assert (extra/'end.pt').is_file()
        logs=list(map(json.loads,(extra/'steps.jsonl').read_text().splitlines()))
        assert logs[-1]['block']==40 or logs[-1]['ok']==logs[-2]['ok']==N
        for r in logs:
            with np.load(extra/f"{r['block']}.npz") as d:
                aa,ww,hh=d['ans'].argmax(1),d['w'].argmax(1),d['cond'].argmax(2)
                if r['block']==0:
                    assert np.array_equal(aa,a) and np.array_equal(ww,w) and np.array_equal(hh,h)
                assert np.array_equal(hh[I,ww],aa) and (aa==Y).sum()==r['ok']
                assert np.bincount(ww,minlength=7).tolist()==r['writes']
                assert r['best_const']==(hh==Y[:,None]).sum(0).max()
                extension.append({k:v for k,v in r.items() if k!='writes'})
        append(f'free_{seed}',ww,hh,aa)
    return records,curve,extension


if __name__=='__main__':
    data,curve,extension=gather()
    out=HERE/'decisions.npz'
    with out.open('xb') as f:
        np.savez_compressed(f,**data)
    models,pairs=evaluate(out)
    for name,rows in (('models',models),('pairs',pairs),('training',curve),('extension',extension)):
        table(name,rows,True)

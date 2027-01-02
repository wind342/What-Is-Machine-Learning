"""Export the exact measurements used in the figures. No model calls."""
import csv, json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parents[1] / 'experiments'
I, C, T, S = [EXP / k for k in ('implicit_context_v1','context_scratch_v1',
                               'inference_draft_v1','scratchpad_nonuniqueness_v1')]
sys.path.insert(0, str(I))
from streams import check, ARCHS, SEEDS

def read(path):
    with path.open(encoding='utf8') as f:
        return list(csv.DictReader(f))

def item(rows, **keys):
    r, = [r for r in rows if all(r[k]==str(v) for k,v in keys.items())]
    return r

def collect():
    a,b,ij=check()
    i,j=ij.T
    r,c,t=read(I/'results.csv'),read(C/'scores.csv'),read(T/'scores.csv')
    out={'context':{}, 'routes':{}, 'choices':{}, 'witness':{}}
    for arch in ARCHS:
        out['context'][arch]={}
        for arm in 'ABC':
            group=[item(r,arch=arch,arm=arm,seed=s) for s in SEEDS]
            out['context'][arch][arm] = dict(
                next=[float(v['one']) for v in group],
                pairs=[int(v['both']) for v in group])
        out['routes'][arch]={}
        for m in ['direct','blank2','free2','bit_append_2','bit_swap_2','optional']:
            def val(seed):
                if m in ['direct','blank2','free2']:
                    return float(item(c,arch=arch,seed=seed,context='full',mode=m)['held'])
                return float(item(t,key=f'{arch}_{seed}_full_direct',method=m)['held'])
            out['routes'][arch][m]=[val(s) for s in SEEDS]
        assert all(item(c,arch=arch,seed=s,context='short',mode=m)['twins']=='0'
                   for s in SEEDS for m in ('direct','blank1','free1','blank2','free2','blank4','free4'))
    assert sum(out['context']['reach2']['C']['pairs'])==1000
    assert sum(out['context']['transformer']['C']['pairs'])==672
    with np.load(C/'decisions.npz') as d:
        keep=np.ones(len(i),bool)
        sel={}
        for s in SEEDS:
            k=f'reach2_{s}_full_free4__'
            w,z=d[k+'w2'][i],d[k+'w3'][j]
            f,g=d[k+'f2'][i],d[k+'f3'][j]
            idx=np.arange(len(i))
            y,u=a[i,11],b[j,11]
            keep &= (w!=z)&(f[idx,w]==y)&(g[idx,z]==u)
            keep &= (f[idx,z]==(u if s==103 else y)) & (g[idx,w]==(y if s==103 else u))
            sel[s]=np.stack([f==y[:,None],g==u[:,None]],axis=1)
        assert keep.sum()==29
        keep &= ~sel[103].all(axis=1).any(axis=1)
        assert keep.sum()==18
        h=np.flatnonzero(keep)[0]
        out['walks']=[a[i[h],:12].tolist(),b[j[h],:12].tolist()]
        for s in SEEDS:
            k=f'reach2_{s}_full_free4__'
            out['choices'][s]=dict(success=sel[s][h].astype(int).tolist(),
                                  writes=[int(d[k+'w2'][i[h]]),int(d[k+'w3'][j[h]])])
    with np.load(S/'decisions.npz') as d:
        q=[115,167]
        out['questions']=d['x'][q].tolist()
        for s in SEEDS:
            k=f'free_{s}'
            ok=d[k+'_force']==d['y'][:,None]
            assert ok[np.arange(len(ok)),d[k+'_write']].all()
            out['witness'][s]=ok[q].astype(int).tolist()
        assert out['witness'][101]==np.eye(7,dtype=int)[[0,0]].tolist()
        assert out['witness'][102]==np.eye(7,dtype=int)[[2,0]].tolist()
    out['pair_tests']=[r for r in read(S/'pairs.csv') if r['a'].startswith('free_') and r['b'].startswith('free_')]
    assert [int(r['incompatible']) for r in out['pair_tests']]==[533,684,688]
    ring=EXP/'rule30_composition_v1'
    rows=read(ring/'results.csv')
    out['span']={}
    for arch in ARCHS:
        table=[]
        for k in (16,8,4,2,1):
            table.append([int(item(rows,arch=arch,seed=s,arm='D' if k==1 else 'A',
                              horizon=16 if k==1 else k,budget='main')['iterated_to_16']) for s in SEEDS])
        assert table[2]==[65536]*3
        out['span'][arch]=table
    with np.load(ring/'maps.npz') as d:
        m=d['reach2_101_B2']
        for seed in SEEDS:
            assert np.array_equal(m,d[f'reach2_{seed}_B2'])
        rot=((m.astype(int)<<8)&65535)|(m.astype(int)>>8)
        assert (rot!=m).sum()==65216 and np.array_equal(rot[rot],m[m])
        bits=lambda n: [(int(n)>>i)&1 for i in range(16)]
        out['roots']=[[bits(1),bits(t[1]),bits(t[t[1]])] for t in (m,rot)]
    return out

if __name__=='__main__':
    data=collect()
    path=HERE/'measurements.json'
    if '--save' in sys.argv:
        with path.open('x',encoding='utf8') as f:
            json.dump(data,f,indent=2)
            f.write('\n')
    assert json.loads(path.read_text())==json.loads(json.dumps(data))
    print(data['walks'], data['questions'], data['choices'])

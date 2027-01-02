"""Score entire binary functions, with independent CPU replay from saved decisions."""
import sys,json,csv,io
import numpy as np
from data import ROOT,HERE,dataset,examples,compose,HORIZONS,M
from experiments.rule30_full_v1.extract import mobius

OUT=ROOT/'output'/HERE.name
bits,seq,tr,te=dataset()

def count(v,t,j):
    return int((v[j]==t[j]).sum())

def pack():
    records={}
    maps={}
    for f in sorted(OUT.glob('*/log.json')):
        key=f.parent.name
        records[key]=json.loads(f.read_text())
        maps[key]=np.load(f.parent/'map.npy')
    return records,maps

def metrics(records,maps):
    rows=[]
    init={}
    for key,r in records.items():
        arch,seed,arm,k,extra=[r[x] for x in ('arch','seed','arm','k','extra')]
        assert key==f'{arch}_{seed}_{arm}{k}{extra}'
        h=init.setdefault((arch,seed),r['init'])
        assert r['init']==h
        assert r['active']=={'reach2':384483,'transformer':395008}[arch]
        assert r['steps']==(8192 if extra=='_4x' else 2048)
        assert r['calls']==r['steps']*(16 if extra=='_small' else 256)
        assert r['labels']==r['calls']//(k if arm=='B' else 1)
        m=int(extra[2:]) if extra.startswith('_n') else M
        assert r['rows']==m and r['history'][-1][0]==r['steps']
        v=maps[key]
        assert v.dtype==np.uint16 and v.shape==(65536,)
        ids=tr[:M//k] if arm=='C' else tr[:m]
        u,z=examples(seq,ids,arm,k).T
        assert len(np.unique(u))==r['unique_inputs'] and len(ids)==r['starts']
        assert not np.isin(np.r_[u,z],seq[te]).any()
        # For D, report the same trained function at all four horizons.
        for t in (HORIZONS if arm=='D' else [k]):
            calls=1 if arm=='A' else t
            y=compose(v,calls)
            truth=seq[:,t]
            fit=count(y,truth,ids)
            held=count(y,truth,te)
            full=int((y==truth).sum())
            if arm!='D':
                assert [fit,held,full]==r['train_held_full']
            else:
                assert [count(v,seq[:,1],j) for j in [ids,te,slice(None)]]==r['train_held_full']
            row=dict(model=key,horizon=t,arm=arm,arch=arch,seed=seed,budget=extra or 'main',
                     starts=len(ids),unique_label_inputs=r['unique_inputs'],updates=r['steps'],
                     train_calls=r['calls'],label_presentations=r['labels'],seconds=r['seconds'],
                     inference_calls=calls,fit=fit,held=held,held_bits=int((bits[y[te]]==bits[truth[te]]).sum()),
                     full=full,single_call_matches_rule30=int((v==seq[:,1]).sum()),
                     distinct_call_outputs=len(np.unique(v)),iterated_to_16=int((compose(v,16//k if arm=='A' else 16)==seq[:,16]).sum()))
            rows.append(row)
    return rows

def expansion(v):
    c=mobius(bits[v])
    assert np.array_equal(mobius(c),bits[v])
    return int(c.sum()),int(bits[c.any(1)].sum(1).max(initial=0)),np.flatnonzero(c[:,0]).tolist()

def report(records,maps):
    rows=metrics(records,maps)
    out=io.StringIO()
    w=csv.DictWriter(out,fieldnames=rows[0],lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    for r in rows:
        if r['seed']==101 and (r['horizon']==16 or r['arm']=='A') or r['arm']=='B' and r['horizon']==2:
            print(r['model'],r['horizon'],r['fit'],r['held'],r['held_bits'],r['full'],
                  r['single_call_matches_rule30'],r['iterated_to_16'])
    for t in [1,*HORIZONS]:
        n,deg,_=expansion(seq[:,t])
        print('Target',t,'terms',n,'degree',deg)
    key='reach2_101_B2'
    if key in maps:
        n,deg,masks=expansion(maps[key])
        print('B2 single-call ANF',n,deg,'output 0 input masks',masks)
    return out.getvalue()

if __name__=='__main__':
    if '--local' in sys.argv or '--pack' in sys.argv:
        records,maps=pack()
    else:
        records=json.loads((HERE/'runs.json').read_text())
        with np.load(HERE/'maps.npz') as f:
            maps=dict(f)
    s=report(records,maps)
    if '--pack' in sys.argv:
        assert len(records)==len(maps)==78
        with (HERE/'maps.npz').open('xb') as f:
            np.savez_compressed(f,**maps)
        with (HERE/'runs.json').open('x',newline='') as f:
            f.write(json.dumps(records,sort_keys=False,separators=(',',':'))+'\n')
        with (HERE/'results.csv').open('x',newline='') as f:
            f.write(s)
    elif '--local' not in sys.argv:
        assert s==(HERE/'results.csv').read_text()
        print('Verified',len(maps),'binary functions')

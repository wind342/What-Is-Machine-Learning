"""CPU recount of native decisions. Only NumPy is required."""
import csv,sys
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
OUT=HERE.parents[1]/'output'/HERE.name
sys.path.insert(0,str(HERE.parent/'implicit_context_v1'))
from streams import N,K,SEEDS,ARCHS,check,testset

MODES=('direct','blank1','free1','blank2','free2','blank4','free4')
A,B,PAIRS=check()
DATA=[testset(4,'train'),testset(5,'train'),A,B,testset(6,'transfer')]
T=[x[:,N] for x in DATA]
HELD=np.vstack((A,B))
WEIGHT=np.repeat([len(B),len(A)],[len(A),len(B)])
SUFFIX=np.unique(HELD[:,6:N],axis=0,return_inverse=True)[1].ravel()
assert len(PAIRS)==396


def ceiling(code):
    # Best deterministic decoder of (last 5, code) on this evaluation distribution.
    row=SUFFIX*16+code
    weights=np.bincount(row*K+HELD[:,N].astype(int),WEIGHT,minlength=(row.max()+1)*K)
    return 100*weights.reshape(-1,K).max(1).sum()/WEIGHT.sum()


def balanced(arr):
    return round(50*(arr[0].mean()+arr[1].mean()),6)


def recount(arch,seed,ctx,mode,b):
    row=dict(arch=arch,seed=seed,context=ctx,mode=mode)
    free=mode.startswith('free')
    pred=[b[f'p{i}'] for i in range(5)]
    assert all(q.shape==v.shape and q.max()<K for q,v in zip(pred,T))
    ok=[q==v for q,v in zip(pred,T)]
    for i,name in enumerate(('train4','train5','held4','held5','new6')):
        row[name]=int(ok[i].sum())
        if i>=2:
            c=b[f'chain{i}']
            assert c.max()<=6 and np.array_equal(c>0,ok[i])
            row['six_'+name]=int((c==6).sum())
    row['train']=balanced(ok[:2])
    row['held']=balanced(ok[2:4])
    row['chain']=balanced([b[f'chain{i}']==6 for i in (2,3)])
    row['transfer']=round(100*ok[4].mean(),6)
    row['transfer_chain']=round(100*(b['chain4']==6).mean(),6)
    i,j=PAIRS.T
    both=ok[2][i]&ok[3][j]
    row['twins']=int(both.sum())
    if ctx=='short':
        assert not both.any() and np.array_equal(pred[2][i],pred[3][j])
    if not free:
        return row,None
    n=2**int(mode[-1])
    writes=[b[f'w{k}'] for k in range(5)]
    forced=[b[f'f{k}'] for k in range(4)]
    assert all(t.max()<n for t in writes)
    for k,q in enumerate(forced):
        assert q.shape==(len(T[k]),n)
        assert np.array_equal(q[np.arange(len(q)),writes[k]],pred[k])
    weighted=(forced[0]==T[0][:,None]).sum(0)*len(T[1])+(forced[1]==T[1][:,None]).sum(0)*len(T[0])
    const=int(weighted.argmax())
    row['chosen']=const
    row['fixed_train']=round(50*weighted[const]/(len(T[0])*len(T[1])),6)
    row['fixed']=balanced([forced[k][:,const]==T[k] for k in (2,3)])
    row['fixed6']=round(100*(b['const4']==T[4]).mean(),6)
    row['masked']=balanced([b[f'hide{k}']==T[k] for k in (2,3)])
    row['used']=len(np.unique(np.concatenate(writes[2:4])))
    row['ceiling']=round(ceiling(np.concatenate(writes[2:4])),6)
    p,q=writes[2][i],writes[3][j]
    if ctx=='short':
        assert row['masked']==row['held'] and np.array_equal(p,q)
    # The task, final positions and every other token stay fixed in each reader.
    l,r=forced[2][i,q],forced[3][j,p]
    y,z=T[2][i],T[3][j]
    assert np.all(y!=z)
    active=both&(p!=q)
    follow=(l==z)&(r==y)
    stay=(l==y)&(r==z)
    common=((forced[2][i]==y[:,None])&(forced[3][j]==z[:,None])).any(1)
    diag=dict(arch=arch,seed=seed,context=ctx,mode=mode,both=int(both.sum()),
              different=int((p!=q).sum()),active=int(active.sum()),
              follow=int((active&follow).sum()),stay=int((active&stay).sum()),
              mixed=int((active&~follow&~stay).sum()),no_common=int((both&~common).sum()),
              lost_l=int((both&(l!=y)).sum()),lost_r=int((both&(r!=z)).sum()),
              both_hidden=int(((b['hide2'][i]==y)&(b['hide3'][j]==z)).sum()))
    assert diag['no_common']<=diag['active'] and diag['active']==diag['follow']+diag['stay']+diag['mixed']
    return row,diag


def write(name,rows,save):
    columns=list(dict.fromkeys(k for r in rows for k in r))
    if save:
        with (HERE/name).open('x',newline='') as f:
            w=csv.DictWriter(f,fieldnames=columns,lineterminator='\n')
            w.writeheader()
            w.writerows(rows)
    else:
        with (HERE/name).open() as f:
            assert list(csv.DictReader(f))==[{k:str(row.get(k,'')) for k in columns} for row in rows]


def main():
    partial='--partial' in sys.argv
    save='--save' in sys.argv
    assert not (save and partial)
    rows,diag,sums=[],[],[]
    archive={}
    if not (partial or save):
        with np.load(HERE/'decisions.npz') as f:
            archive={k:f[k] for k in f.files}
    for arch in ARCHS:
        for ctx in ('full','short'):
            for mode in MODES:
                group=[]
                for seed in SEEDS:
                    key=f'{arch}_{seed}_{ctx}_{mode}'
                    if partial or save:
                        file=OUT/(key+'.eval')
                        if partial and not file.exists():
                            continue
                        with np.load(file) as f:
                            b={k:f[k] for k in f.files}
                        archive.update({key+'__'+k:v for k,v in b.items()})
                    else:
                        b={k.split('__')[1]:v for k,v in archive.items() if k.startswith(key+'__')}
                    r,t=recount(arch,seed,ctx,mode,b)
                    rows.append(r)
                    group.append(r)
                    if t is not None:
                        diag.append(t)
                if group:
                    summary=dict(arch=arch,context=ctx,mode=mode,seeds=len(group))
                    for field in ('train','held','chain','transfer','transfer_chain','twins','fixed','masked','fixed6','ceiling'):
                        if field in group[0]:
                            summary[field]=round(float(np.mean([r[field] for r in group])),4)
                    sums.append(summary)
                    print(arch,ctx,mode,len(group),*(summary.get(k,'-') for k in ('train','held','chain','transfer','fixed','masked')))
    print('Suffix ceiling',round(ceiling(np.zeros(len(HELD),dtype=int)),3))
    if partial:
        return
    assert len(rows)==84 and len(diag)==36
    with (HERE/'learning.csv').open() as f:
        logs=list(csv.DictReader(f))
    assert len(logs)==420
    for a in ARCHS:
        for s in SEEDS:
            batch=[r for r in logs if r['arch']==a and r['seed']==str(s)]
            assert len({r['initial'] for r in batch})==1 and len(batch)==70
            for ctx in ('short','full'):
                for mode in MODES:
                    assert [int(r['step']) for r in batch if r['context']==ctx and r['mode']==mode]==[256,768,1536,2304,3072]
    if save:
        with (HERE/'decisions.npz').open('xb') as f:
            np.savez_compressed(f,**archive)
    write('scores.csv',rows,save)
    write('swaps.csv',diag,save)
    write('summary.csv',sums,save)
    print('Verified 84 models and 36 sets of forced choices.')


if __name__=='__main__':
    main()

"""Recompute metrics using only NumPy, the stream generator and saved decisions."""
from pathlib import Path
import csv, sys
import numpy as np
from streams import check, testset, corpus, SEEDS, ARMS, ARCHS, N, K

HERE=Path(__file__).resolve().parent


def keys(x):
    diff=np.diff(x.astype(np.int64),axis=-1)%K
    return diff@(K**np.arange(diff.shape[-1]))


def verify_streams():
    a,b,p=check()
    held=np.vstack((a,b))
    print('Held words by period and twins:',len(a)//K,len(b)//K,len(p))
    keep=np.ones(len(held),dtype=bool)
    for s in SEEDS:
        d=corpus(s)
        for arm,z in d.items():
            # One representative per rotation of the ring.
            zz=z[:,::K].reshape(-1,17)
            assert not np.isin(keys(held),keys(zz)).any()
            overlap=np.isin(keys(held[:,:N]),keys(zz[:,:N])).sum()
            print(s,arm,'overlapping 11-symbol starts',overlap)
            # Secondary sensitivity. Also remove matches at noninitial offsets.
            hk=keys(held[:,:N])
            for j in range(18-N):
                keep &= ~np.isin(hk,keys(zz[:,j:j+N]))
        # Matching both directed transitions and all starting sites fixes bigram counts.
        q=lambda f: np.sort(np.diff(d[f][:,::K].astype('int16'),axis=-1)%K,axis=1)
        assert np.array_equal(q('B'),q('C'))
    a,b=a.astype(int),b.astype(int)
    for lag in range(1,N):
        acc=[]
        for x in (a,b):
            h=(x[:,N-1]+x[:,N-lag]-x[:,N-lag-1])%K
            acc.append(h==x[:,N])
        print('fixed lag',lag,'balanced',round(50*sum(g.mean() for g in acc),3),
              'both',int((acc[0][p[:,0]]&acc[1][p[:,1]]).sum()))
    for x in (a,b):
        print('unseen target',int((x[:,:N]!=x[:,N,None]).all(1).sum()))
    print('common no-overlap subsets',keep[:len(a)].sum(),keep[len(a):].sum())
    return {'held4':keep[:len(a)],'held5':keep[len(a):]}


def write_csv(filename,rows):
    path=HERE/filename
    if '--save' in sys.argv:
        with path.open('x',newline='') as f:
            w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
            w.writeheader()
            w.writerows(rows)
    else:
        with path.open() as f:
            assert list(csv.DictReader(f))==[{k:str(v) for k,v in r.items()} for r in rows]


def summarize(keep):
    a,b,pairs=check()
    data={'train4':testset(4,'train'),'train5':testset(5,'train'),
          'held4':a,'held5':b,'new6':testset(6,'transfer')}
    result=[]
    curves=[]
    with (HERE/'learning.csv').open() as f:
        log=list(csv.DictReader(f))
    total_diff=0
    all_twins=[]
    conflict={}
    for split,x in [('held4',a.astype(int)),('held5',b.astype(int))]:
        def use_lag(k):
            return (x[:,N-1]+x[:,N-k]-x[:,N-k-1])%K
        conflict[split]=use_lag(4)!=use_lag(5)
    with np.load(HERE/'decisions.npz') as raw:
        assert len(raw.files)==90
        for arch in ARCHS:
            for arm in ARMS:
                group=[]
                for s in SEEDS:
                    row=dict(arch=arch,arm=arm,seed=s)
                    end,=[r for r in log if r['arch']==arch and r['arm']==arm and
                          int(r['seed'])==s and r['step']=='4000']
                    hits={}
                    for split,x in data.items():
                        preds=raw[f'{arch}_{s}_{arm}_{split}']
                        assert preds.shape==(len(x),22) and preds.max()<K
                        full,free=preds[:,:16],preds[:,16:]
                        total_diff+=int((full[:,N-1]!=free[:,0]).sum())
                        if split in end:
                            assert int((full[:,N-1]==x[:,N]).sum())==int(end[split])
                        hit=free[:,0]==x[:,N]
                        hits[split]=hit
                        row[split]=int(hit.sum())
                        row['n_'+split]=len(x)
                        row['six_'+split]=int((free==x[:,N:]).all(1).sum())
                        novel=(x[:,:N]!=x[:,N,None]).all(1)
                        row['novel_'+split]=int(hit[novel].sum())
                        row['nnovel_'+split]=int(novel.sum())
                        curves.append(dict(arch=arch,arm=arm,seed=s,split=split,n=len(x),
                            **{f'p{j+1}':int(h) for j,h in enumerate((full==x[:,1:]).sum(0))}))
                    joint=hits['held4'][pairs[:,0]] & hits['held5'][pairs[:,1]]
                    row['both']=int(joint.sum())
                    row['n_both']=len(pairs)
                    for t,mask in keep.items():
                        row['clean_'+t]=int(hits[t][mask].sum())
                        row['nclean_'+t]=int(mask.sum())
                    row['clean']=round(50*sum(hits[t][mask].mean() for t,mask in keep.items()),6)
                    if arm=='C':
                        all_twins.append(joint)
                    for key,pre in [('one',''),('six','six_'),('novel','novel_')]:
                        denom='nnovel_' if key=='novel' else 'n_'
                        row[key]=round(50*sum(row[pre+t]/row[denom+t] for t in ('held4','held5')),6)
                    result.append(row)
                    group.append([row['one'],row['six'],row['novel'],100*row['both']/len(pairs),
                                  100*row['new6']/row['n_new6'],100*row['six_new6']/row['n_new6']])
                def pct(num,den):
                    return 100*sum(r[num] for r in result[-3:])/sum(r[den] for r in result[-3:])
                print('4/5, clean',round(pct('held4','n_held4'),3),
                      round(pct('held5','n_held5'),3),round(np.mean([r['clean'] for r in result[-3:]]),3))
                if arm=='C':
                    for split,m in conflict.items():
                        n=sum((raw[f'{arch}_{s}_{arm}_{split}'][m,16]==data[split][m,N]).sum() for s in SEEDS)
                        print(arch,split,'lag disagreement',n,3*m.sum())
                print(arch,arm,'one six novel twins transfer transfer6',
                      np.round(np.mean(group,axis=0),3),'per-seed',np.round(np.array(group)[:,0],2))
    shared=np.all(all_twins,axis=0)
    print('All C solve',shared.sum(),'pairs. Full/prefix differences',total_diff)
    novel_pairs=(a[:,:N]!=a[:,N,None]).all(axis=1)[pairs[:,0]] & (b[:,:N]!=b[:,N,None]).all(axis=1)[pairs[:,1]]
    print('Both novel in twin set, solved by all',novel_pairs.sum(),(shared&novel_pairs).sum())
    if (shared&novel_pairs).any():
        i,j=pairs[np.flatnonzero(shared&novel_pairs)[0]]
        print('example',a[i],b[j])
    write_csv('results.csv',result)
    write_csv('curves.csv',curves)


if __name__=='__main__':
    keep=verify_streams()
    if '--design' not in sys.argv:
        summarize(keep)

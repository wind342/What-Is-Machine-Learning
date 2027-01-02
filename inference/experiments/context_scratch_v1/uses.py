"""Secondary frozen-reader checks. No training or probe fitting."""
from audit import *


def diagnose(b):
    n=b['f2'].shape[1]
    rates=[]
    for k in (2,3):
        t=T[k][:,None]
        response=b[f'f{k}']
        draft=b[f'w{k}']
        correct=response==t
        freq=np.bincount(draft,minlength=n)/len(draft)
        # Reassign whole strings independently within a period while preserving
        # the exact marginal frequencies in expectation. Each row may keep its write.
        random_acc=(correct.mean(axis=0)*freq).sum()
        sensitive=(response!=response[:,:1]).any(1)
        necessary=correct.any(1)&~correct.all(1)
        rates.append([random_acc,sensitive.mean(),necessary.mean(),correct.any(1).mean()])
    random_acc,sensitive,necessary,possible=100*np.mean(rates,axis=0)
    return dict(reassigned=round(random_acc,6),sensitive=round(sensitive,6),
                correctness_varies=round(necessary,6),oracle=round(possible,6))


def run():
    partial='--partial' in sys.argv
    if not partial:
        bundle=np.load(HERE/'decisions.npz')
    lst=[]
    for a in ARCHS:
        for c in ('full','short'):
            for m in ('free1','free2','free4'):
                for s in SEEDS:
                    key=f'{a}_{s}_{c}_{m}'
                    if partial:
                        if not (OUT/(key+'.eval')).exists():
                            continue
                        b=np.load(OUT/(key+'.eval'))
                    else:
                        b={v[len(key)+2:]:bundle[v] for v in bundle.files if v.startswith(key+'__')}
                    r,d=recount(a,s,c,m,b)
                    q=diagnose(b)
                    assert q['oracle']>=r['held']-.00001
                    row=dict(arch=a,seed=s,context=c,mode=m,actual=r['held'],**q)
                    lst.append(row)
                    if c=='full':
                        print(key,*[round(row[x],2) for x in ('actual','reassigned','sensitive')],
                              *[d[x] for x in ('active','follow','stay','mixed','no_common')])
    if not partial:
        assert len(lst)==36
        write('uses.csv',lst,'--save' in sys.argv)


if __name__=='__main__':
    run()

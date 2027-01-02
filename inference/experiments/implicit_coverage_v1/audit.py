"""Recompute terminal scores on CPU. --save imports local training logs once."""
from pathlib import Path
import csv, hashlib, io, sys
import numpy as np

HERE=Path(__file__).resolve().parent
PARENT=HERE.parent/'implicit_context_v1'
ROOT=HERE.parents[1]/'output'/HERE.name
sys.path.insert(0,str(PARENT))
from streams import check, SEEDS, ARCHS, N, K

runs=['r2_C','r2_C_x3','r3_C','r3_C_x3','r3_B']
a,b,p=check()
x=np.vstack((a,b)).astype(int)
assert (len(a),len(b),len(p))==(704,2860,396)

def pack():
    from train_coverage import build, check_inputs, evaluate, pool
    saved={}
    with (PARENT/'learning.csv').open() as f:
        old=list(csv.DictReader(f))
    for tag in runs:
        arm=tag[3]
        r=int(tag[1])
        loc=ROOT/tag
        with ((PARENT if tag=='r2_C' else loc)/'learning.csv').open() as f:
            log=list(csv.DictReader(f))
        for seed in SEEDS:
            moves=build(seed,r)[arm]
            z,hits=check_inputs(moves,arm)
            h=hashlib.sha256(z.tobytes()*(3 if tag.endswith('x3') else 1)).hexdigest()
            print(tag,seed,'matched prefixes',hits.sum(),flush=True)
            for arch in ARCHS:
                ident=f'{arch}_{seed}'
                match=lambda t: t['arch']==arch and int(t['seed'])==seed and t['arm']==arm
                rows=list(filter(match,log))
                assert len(rows)==7 and {t['corpus'] for t in rows}=={h}
                assert {t['init'] for t in rows}=={t['init'] for t in old if match(t)}
                if tag!='r2_C':
                    y=np.load(loc/(ident+'.npy'))
                    replay=evaluate(arch,seed,loc/f'{ident}_{arm}.pt')
                    assert np.array_equal(y,replay)
                    if not tag.endswith('x3'):
                        assert [int(rows[-1][f'held{k}']) for k in (4,5)]==counts(y)
                    saved[tag+'_'+ident]=y
    with (HERE/'decisions.npz').open('xb') as f:
        np.savez_compressed(f,**saved)

def counts(y):
    ok=y[:,0]==x[:,N]
    return [int(ok[:len(a)].sum()),int(ok[len(a):].sum())]

def balanced(z):
    return 50*(z[:len(a)].mean()+z[len(a):].mean())

def audit(write):
    s=io.StringIO()
    out=csv.writer(s,lineterminator='\n')
    out.writerow('run arch seed correct4 correct5 balanced_percent pairs_correct six_exact_percent errors predicts_pm3 four_errors_follow_five'.split())
    old=np.load(PARENT/'decisions.npz')
    new=np.load(HERE/'decisions.npz')
    assert len(new.files)==24
    for tag in runs:
        for arch in ARCHS:
            group=[]
            for seed in SEEDS:
                if tag=='r2_C':
                    y=np.vstack([old[f'{arch}_{seed}_C_held{k}'][:,16:] for k in (4,5)])
                else:
                    y=new[f'{tag}_{arch}_{seed}']
                assert y.shape==(3564,6) and y.dtype==np.uint8 and y.max()<K
                ok=y==x[:,N:]
                one=ok[:,0]
                twins=one[p[:,0]] & one[len(a)+p[:,1]]
                delta=(y[:,0]-x[:,N-1])%K
                follows5=delta==(x[:,6]-x[:,5])%K
                row=[*counts(y),round(balanced(one),7),int(twins.sum()),round(balanced(ok.all(1)),7),
                     int((~one).sum()),int(np.isin(delta,[3,K-3]).sum()),int((~one & follows5)[:len(a)].sum())]
                group.append(row)
                out.writerow([tag,arch,seed,*row])
            v=np.array(group)
            print(tag,arch,'seeds',v[:,2].round(4),'means next/six',v[:,[2,4]].mean(0).round(5),
                  'totals 4/5/pairs/errors/pm3/follow5',v[:,[0,1,3,5,6,7]].sum(0).astype(int))
    path=HERE/'scores.csv'
    if write:
        with path.open('x',newline='') as f:
            f.write(s.getvalue())
    assert path.read_text()==s.getvalue()

if __name__=='__main__':
    save=sys.argv[1:]==['--save']
    if save:
        pack()
    audit(save)

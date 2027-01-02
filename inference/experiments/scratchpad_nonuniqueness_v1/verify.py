"""CPU check of every natural prediction and all possible global symbol renamings."""
import itertools
import csv
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
P = list(itertools.permutations(range(4)))
X = np.array([f+g+(q,) for f,g,q in itertools.product(P,P,range(4))])
N = len(X)
I = np.arange(N)
Z = X[I,X[:,8]]
Y = X[I,4+Z]
GROUPS = np.argsort((I//96)*16+4*X[:,8]+Y).reshape(384,6)
U,V = np.triu_indices(6,1)
L,R = GROUPS[:,U].ravel(),GROUPS[:,V].ravel()
assert np.array_equal(X[L,:4],X[R,:4])
assert all(np.array_equal(k[L],k[R]) for k in (X[:,8],Z,Y))
PERMS = np.array(list(itertools.permutations(range(7))),dtype='u1')
BITS = 1 << np.arange(7)
# Given a mask of correct symbols in A, return the renamed mask for each bijection.
RENAME = (((np.arange(128)[:,None] & BITS)>0).astype(int) @ BITS[PERMS].T).T.astype('u1')


def best_decoder(context,w):
    # Score of the best possible deterministic decoder, with arbitrary capacity.
    group = context*7+w
    cells = np.bincount(group*4+Y,minlength=4*(group.max()+1)).reshape(-1,4)
    return cells.max(1).sum()


def description(key,w,h):
    a = h[I,w]
    ok = h==Y[:,None]
    # Best reader accuracy with a supplied code that depends on the first result only.
    zmax = sum(ok[Z==j].sum(0).max() for j in range(4))
    return dict(model=key,natural=sum(a==Y),tokens=len(np.unique(w)),blank=ok[:,6].sum(),
                best_fixed=ok.sum(0).max(),best_from_first=zmax,
                ceiling_g_t=best_decoder(I//4%24,w),
                ceiling_f_g_t=best_decoder(I//4,w),
                ceiling_g_q_t=best_decoder(I%96,w),
                ceiling_f_q_t=best_decoder(I//96*4+I%4,w),
                must_write_one=(ok.sum(1)==1).sum(),
                follows_second_table=(h[:,:4]==X[:,4:8]).sum(),
                numeric_replacements_keep=ok[:,:4].sum()-ok[I,Z].sum(),
                varied_groups=(np.ptp(w[GROUPS],axis=1)>0).sum(),
                swaps_both_lost=((a[L]==Y[L])&(a[R]==Y[R])&~ok[L,w[R]]&~ok[R,w[L]]).sum())


def compare(a,b):
    wa,ha=a
    wb,hb=b
    assert np.array_equal(ha[I,wa],Y) and np.array_equal(hb[I,wb],Y)
    # For any common writer, even a new arbitrary 2304-entry lookup, both
    # readers must have a shared successful token on every row after renaming.
    ma = ((ha==Y[:,None])@BITS).astype('u1')
    mb = ((hb==Y[:,None])@BITS).astype('u1')
    match = (PERMS[:,wa]==wb).sum(1)
    compatible = ((RENAME[:,ma]&mb)>0).sum(1)
    best = int(compatible.argmax())
    p = PERMS[best]
    assert (np.any((ha==Y[:,None])&(hb[:,p]==Y[:,None]),axis=1)).sum()==compatible.max()
    # Does exchanging naturally occurring symbols affect the two models differently?
    # All ordered recipient/donor pairs including identical questions.
    changed = 0
    for lo in range(0,N,128):
        idx = I[lo:lo+128]
        changed += int(np.count_nonzero(ha[idx[:,None],wa]!=hb[idx[:,None],wb]))
    # A two-question certificate. Prefer identical first table, query and answer.
    # Exactly one symbol works on each row for each model.
    single = ((ha==Y[:,None]).sum(1)==1)&((hb==Y[:,None]).sum(1)==1)
    candidates = single[L]&single[R]&((wa[L]==wa[R])!=(wb[L]==wb[R]))
    pair = (-1,-1)
    if candidates.any():
        j = np.flatnonzero(candidates)[0]
        pair = (L[j],R[j])
    elif compatible.max()<N:
        for i in np.flatnonzero(single):
            hit = np.flatnonzero(single&((wa==wa[i])!=(wb==wb[i])))
            if len(hit):
                pair=(i,hit[0])
                break
    if pair[0]>=0:
        assert compatible.max()<N
    return dict(best_matches=int(match.max()),unmatched=N-int(match.max()),
                max_shared_rows=int(compatible.max()),incompatible=N-int(compatible.max()),
                best_rename=''.join(map(str,p)),different_swap_answers=changed,
                witness1=pair[0],witness2=pair[1])


def evaluate(source):
    with np.load(source) as d:
        assert np.array_equal(d['x'],X) and np.array_equal(d['y'],Y)
        names=list(map(str,d['keys']))
        raw={k:(d[k+'_write'],d[k+'_force']) for k in names}
        for k,(w,h) in raw.items():
            assert np.array_equal(h[I,w],d[k+'_answer'])
    models=[description(k,*r) for k,r in raw.items()]
    exact=[r['model'] for r in models if r['natural']==N]
    pairs=[dict(a=a,b=b,**compare(raw[a],raw[b])) for a,b in itertools.combinations(exact,2)]
    return models,pairs


def table(name,rows,write=False):
    path=HERE/(name+'.csv')
    if write:
        with path.open('x',newline='',encoding='utf8') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
            w.writeheader()
            w.writerows(rows)
    with path.open(encoding='utf8') as f:
        assert list(csv.DictReader(f))==[{k:str(v) for k,v in r.items()} for r in rows]


if __name__=='__main__':
    models,pairs=evaluate(HERE/'decisions.npz')
    table('models',models)
    table('pairs',pairs)
    print('Verified',len(models),'models,',len(pairs),'exact pairs,',len(PERMS),'renamings per pair.')

"""Only sees a model's decoded table, in binary integer order. No generator import."""
from itertools import combinations
import json
import sys
from pathlib import Path
import numpy as np

N=16
ALL=np.arange(1<<N)
X=((ALL[:,None] >> np.arange(N)) & 1).astype('u1')


def mobius(table):
    c=table.copy()
    for j in range(N):
        v=c.reshape(-1,2,1<<j,N)
        v[:,1]^=v[:,0]
    return c


def apply(x,rule):
    code=np.zeros_like(x)
    for offset in rule['offsets']:
        code=2*code+np.roll(x,-offset,axis=-1)
    return np.asarray(rule['lut'],dtype='u1')[code]


def roots(table):
    # Any one or two inputs fit in a three-tap table with unused arguments.
    # The same update acts at each position. Distances and truth tables are free.
    tests=np.random.default_rng(1053).choice(len(X),12,replace=False)
    luts=((np.arange(256)[:,None]>>np.arange(8)) & 1).astype('u1')
    answer=[]
    for taps in combinations(range(-7,9),3):
        state=X[tests][None,:,:]
        for _ in range(4):
            code=sum(np.roll(state,-d,axis=2)*w for d,w in zip(taps,(4,2,1)))
            state=luts[np.arange(256)[:,None,None],code]
        for idx in np.flatnonzero((state==table[tests]).all(axis=(1,2))):
            rule=dict(offsets=list(taps),lut=luts[idx].tolist())
            y=X
            for _ in range(4):
                y=apply(y,rule)
            if np.array_equal(y,table):
                answer.append(rule)
    return answer


def extract(path,out):
    table=np.load(path,allow_pickle=False)
    assert table.shape==X.shape and (table<=1).all()
    out.mkdir(parents=True,exist_ok=False)
    c=mobius(table)
    assert np.array_equal(mobius(c),table)
    masks=[np.flatnonzero(col).tolist() for col in c.T]
    (out/'equations.json').write_text(json.dumps(masks))
    degree=np.bincount([k.bit_count() for row in masks for k in row],minlength=N+1)
    rot=(np.roll(X,1,axis=1) @ (1<<np.arange(N)))
    mismatches=int(np.any(table[rot]!=np.roll(table,1,axis=1),axis=1).sum())
    # Every iterate of a translation-equivariant map is translation-equivariant.
    candidates=[] if mismatches else roots(table)
    res=dict(terms=int(c.sum()),degrees=degree.tolist(),per_coordinate=c.sum(0).tolist(),
             rotation_disagreements=mismatches,roots=candidates)
    (out/'extracted.json').write_text(json.dumps(res,indent=2))
    print(path,json.dumps(res),flush=True)


if __name__=='__main__':
    extract(Path(sys.argv[1]),Path(sys.argv[2]))

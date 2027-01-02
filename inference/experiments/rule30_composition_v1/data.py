from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT))
from experiments.rule30_full_v1.data import step

HORIZONS=(2,4,8,16)
M=16384
BATCH=256
STEPS=2048

def dataset():
    u=np.arange(65536)
    bits=((u[:,None]>>np.arange(16))&1).astype(np.uint8)
    nxt=step(bits)@(1<<np.arange(16))
    assert nxt[0]==0 and nxt[-1]==0 and nxt[1]==32771
    seq=[u]
    for _ in range(16):
        seq.append(nxt[seq[-1]])
    seq=np.stack(seq,1)
    assert len(np.unique(seq[:,4]))==56815
    perm=np.random.default_rng(2701).permutation(len(u))
    test=perm[:1024]
    used=np.unique(seq[test])
    eligible=perm[~np.isin(seq[perm],used).any(1)]
    train=eligible[:M]
    assert len(train)==M and not np.intersect1d(seq[train],used).size
    return bits,seq,train,test

def examples(seq,tr,arm,k):
    if arm in ('A','B'):
        return seq[tr][:,[0,k]]
    if arm=='D':
        return seq[tr,:2]
    assert arm=='C'
    s=seq[tr,:k+1]
    return np.stack([s[:,:-1],s[:,1:]],2).reshape(-1,2)

def compose(table,k):
    states=np.arange(65536)
    for _ in range(k):
        states=table[states]
    return states

if __name__=='__main__':
    bits,states,tr,te=dataset()
    print('train,test',len(tr),len(te),'test path states',len(np.unique(states[te])))
    for k in HORIZONS:
        assert np.array_equal(compose(states[:,1],k),states[:,k])
        for arm in 'ABCD':
            x,y=examples(states,tr[:M//k] if arm=='C' else tr,arm,k).T
            assert len(x)==M and np.array_equal(states[x,k if arm in 'AB' else 1],y)
            print(k,arm,len(np.unique(x)),int(x[0]),int(y[0]))

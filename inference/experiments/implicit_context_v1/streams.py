"""Build opaque continuations and verify splits without exposing generator state."""
from itertools import product
import numpy as np

K=11
MOVES=np.array([-2,-1,1,2])
SEEDS=(101,102,103)
ARMS=('A','B','C')
ARCHS=('reach2','transformer')
STEPS=4000
BATCH=176
N=11


def partition(k):
    groups={}
    for w in product(range(4),repeat=k):
        orbit={w[i:]+w[:i] for i in range(k)}
        if len(orbit)!=k:
            continue
        key=min(tuple((m-v[0])%4 for m in v) for v in orbit)
        groups.setdefault(key,[]).append(w)
    keys=sorted(groups)
    np.random.default_rng(5700+k).shuffle(keys)
    subset=lambda ks: MOVES[np.array([w for z in ks for w in groups[z]])]
    cut=round(len(keys)/4)
    return subset(keys[cut:]),subset(keys[:cut])


def paths(d):
    x=np.pad(d.cumsum(-1),[(0,0)]*(d.ndim-1)+[(1,0)])
    # Include every translation, preserving each move.
    return ((x[...,None,:]+np.arange(K)[:,None])%K).astype(np.uint8)


def testset(k,split):
    tr,te=partition(k)
    v={'train':tr,'held':te,'transfer':np.vstack((tr,te))}[split]
    return paths(v[:,np.arange(16)%k]).reshape(-1,17)


def twins(a,b):
    index={}
    for j,r in enumerate(b):
        index.setdefault(bytes(r[N-5:N]),[]).append(j)
    pairs=np.array([(i,j) for i,r in enumerate(a) for j in index.get(bytes(r[N-5:N]),[])
                    if r[N]!=b[j,N]])
    i,j=pairs.T
    assert np.array_equal(a[i,N-5:N],b[j,N-5:N]) and (a[i,N]!=b[j,N]).all()
    return pairs


def corpus(seed):
    rng=np.random.default_rng(seed+1000)
    per=BATCH//(2*K)
    bs=[]
    cs=[]
    for k in (4,5):
        tr,te=partition(k)
        w=tr[rng.integers(len(tr),size=(STEPS,per))]
        assert len(np.unique(w.reshape(-1,k),axis=0))==len(tr)
        c=w[:,:,np.arange(16)%k]
        b=c.copy()
        for t in range(k,16,k):
            idx=rng.random((STEPS,per)).argsort(1)
            b[:,:,t:t+k]=c[np.arange(STEPS)[:,None],idx,t:t+k]
        bs.append(b)
        cs.append(c)
    b,c=[np.concatenate(z,axis=1) for z in (bs,cs)]
    assert np.array_equal(np.sort(b,axis=1),np.sort(c,axis=1))
    a=rng.integers(K,size=b.shape)
    return {f:paths(d).reshape(STEPS,BATCH,17) for f,d in zip(ARMS,(a,b,c))}


def check():
    for k in (4,5,6):
        tr,te=partition(k)
        for rows in (tr,te):
            s=set(map(tuple,rows))
            assert all(tuple(np.roll(r,1)) in s for r in rows)
            assert all((np.roll(rows,j,axis=1)!=rows).any(axis=1).all() for j in range(1,k))
            assert all((rows==m).sum(0).tolist()==[len(rows)//4]*k for m in MOVES)
        assert not set(map(tuple,tr))&set(map(tuple,te))
    a,b=[testset(k,'held') for k in (4,5)]
    pairs=twins(a,b)
    assert len(np.unique(np.vstack((a,b))[:,:N],axis=0))==len(a)+len(b)
    return a,b,pairs


if __name__=='__main__':
    a,b,pairs=check()
    for k in (4,5,6):
        print(k,[len(r) for r in partition(k)])
    i,j=pairs[0]
    print('pairs',len(pairs),'example',a[i],b[j])
    for s in SEEDS:
        d=corpus(s)
        print(s,d['C'][0,0],d['B'][0,0])
        for r in (a,b):
            # Compare complete walks via their displacements, independent of starting site.
            held={bytes(v) for v in r[::K]}
            for z in d.values():
                assert not held.intersection(map(bytes,z[:,::K].reshape(-1,17)))

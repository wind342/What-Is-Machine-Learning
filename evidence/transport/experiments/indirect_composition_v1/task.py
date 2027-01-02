"""Random permutations, stratified by query and the two possible answers."""
import itertools
from pathlib import Path
import numpy as np

OUT = Path(__file__).resolve().parents[2]/"output"/"indirect_composition_v1"
N, TEST, BATCH = 114688, 8960, 896
MODES = ("agree","forward","reverse")
MODELS = ("mlp","reach","transformer")


def answers(x):
    i = np.arange(len(x))
    f,g,q = x[:,:8],x[:,8:16],x[:,16]
    return g[i,f[i,q]], f[i,g[i,q]]


def sample(tables,n,agree,rng,used):
    # Equal counts per (q,y) in the ambiguous arm, and per (q,y1,y2)
    # with y1 != y2 in the two directional arms. No permutations in common
    # across train and test. Exclude reversed copies of each table pair.
    quota,rem = divmod(n,64 if agree else 448)
    assert rem==0
    left = np.full(512,quota)
    count = 0
    parts = []
    for _ in range(100):
        a,b = rng.integers(len(tables),size=(2,262144))
        q = rng.integers(8,size=len(a))
        u = tables[b,tables[a,q]]
        v = tables[a,tables[b,q]]
        key = 64*q+8*u+v
        valid = ((u==v)==agree) & (a!=b) & (left[key]>0)
        selected = []
        for j in np.flatnonzero(valid):
            k = key[j]
            if not left[k]:
                continue
            ident = (min(a[j],b[j]),max(a[j],b[j]))
            if ident in used:
                continue
            used.add(ident)
            left[k] -= 1
            selected.append(j)
        z = np.asarray(selected,dtype=np.int64)
        parts.append(np.column_stack([tables[a[z]],tables[b[z]],q[z]]))
        count += len(z)
        if count==n:
            break
    assert count==n
    x = np.concatenate(parts)[rng.permutation(n)]
    u,v = answers(x)
    assert np.all((u==v)==agree)
    for value in (u,v,x[:,-1]):
        assert np.all(np.bincount(value,minlength=8)==n//8)
    for row,l,r in zip(x[:32],u[:32],v[:32]):
        f,g,q = row[:8],row[8:16],row[-1]
        assert g[f[q]]==l and f[g[q]]==r
    return x.astype(np.int64)


def make():
    rng = np.random.default_rng(401)
    tables = np.asarray(list(itertools.permutations(range(8))),dtype=np.int64)
    rng.shuffle(tables)
    arrays = {}
    for name,bank,n in (("train",tables[4096:],N),("test",tables[:4096],TEST)):
        used = set()
        for kind in ("agree","conflict"):
            arrays[name+"_"+kind] = sample(bank,n,kind=="agree",rng,used)
        assert len(used)==2*n
    return arrays


def arm(arrays,mode):
    x = arrays["train_agree" if mode=="agree" else "train_conflict"]
    return x, answers(x)[int(mode=="reverse")]

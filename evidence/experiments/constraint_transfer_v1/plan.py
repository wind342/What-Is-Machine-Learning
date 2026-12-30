"""Freeze query masks for the original panels, a PFH replication and crossover."""
from census import *
def row(m,y,q):
    return [int(m),int(y),int(q)]
def switches(tasks):
    samples=[]
    for m,a,b,c,k in tasks:
        m,a,b,c,k=map(int,(m,a,b,c,k))
        if (a>>k)&1==0:a,b=b,a
        focus=(a^b)^(1<<k)
        assert C[focus]==5 and not (focus&m)
        samples.append([row(m|1<<u,t&(m|1<<u),focus) for u,t in [(c,a),(k,a),(k,b)]])
    return np.array(samples)
def match(b,rng):
    # Same control criteria as Section 5, including the four shared observations.
    m,y,n,f,_=b.T
    neg=b[(n==20)&(f==0)]
    pos=b[(n==20)&(C[f]==4)]
    j,l=neg[:,:2].T
    used=np.zeros(len(j),bool)
    pairs=[]
    for m,y,_,f,_ in pos[rng.permutation(len(pos))]:
        candidates=np.flatnonzero((C[m&j]==4)&((m&j&(y^l))==0)&((j&f)==0)&(C[y]==C[l])&~used)
        if len(candidates):
            k=rng.choice(candidates)
            used[k]=True
            pairs.append([row(m,y,f),row(j[k],l[k],f)])
    print('PFH matches',len(pairs))
    return np.array(pairs)
def main():
    rng=np.random.default_rng(302)
    prior=ROOT/'output/target_determination_v1'
    if not all(p.is_file() for p in [prior/'pairs.npy',prior/'plan.json',sign.OUT/'results.json']):
        raw=(HERE/'design.csv').read_text(encoding='utf8').replace('\r\n','\n')
        frozen=raw.replace('\n','\r\n').encode()
        assert hashlib.sha256(frozen).hexdigest()=='adc64fe096d274b113978a1cfe52d49d1d0c5218ac817764c541c12047627e7f'
        records=list(csv.DictReader(raw.splitlines()))
        sets,selection={},{}
        for name in dict.fromkeys(r['panel'] for r in records):
            rows=[r for r in records if r['panel']==name]
            size=1+int(rows[-1]['group'])
            sets[name]=np.array([[int(r[k]) for k in ['observed','ones','queries']] for r in rows]).reshape(size,-1,3)
            selection[name]=np.unique([int(r['group']) for r in rows if r['gpu']=='1'])
        np.savez(OUT/'design.npz',**sets)
        np.savez(OUT/'subset.npz',**selection)
        (OUT/'design.csv').write_bytes(frozen)
        return
    a,b=[np.load(OUT/(n+'.npz'))['scan'].astype(int) for n in ('sign','pfh')]
    assert hashlib.sha256((prior/'pairs.npy').read_bytes()).hexdigest()==json.loads((prior/'plan.json').read_text())['hashes']['pairs.npy']
    orig=np.load(prior/'pairs.npy').astype(int)
    orig[:,1,2]=orig[:,0,2]
    origsw=switches(json.loads((sign.OUT/'results.json').read_text())['tasks'])
    pool=np.load(OUT/'pfh.npz')['switch'].astype(int)
    tasks=[]
    for m,u,v in pool[rng.choice(len(pool),128,replace=False)]:
        c=rng.choice(np.flatnonzero(((m|(u^v))&B)==0))
        k=rng.choice(np.flatnonzero((u^v)&B))
        tasks.append((m,u,v,c,k))
    sets=dict(sign20=orig,pfh20=match(b,rng),sign_switch=origsw,pfh_switch=switches(tasks))
    conflict=a[:,3]&b[:,3]&(a[:,4]^b[:,4])
    equal=(a[:,2]==20)&(b[:,2]==20)
    for name,j,q in [('conflict',conflict>0,conflict),('equal',equal,65535^a[:,0])]:
        sets[name]=np.column_stack([a[j,:2],q[j]])[:,None,:]
    from collections import Counter
    print('equal counts (sign, PFH)', Counter(zip(C[a[equal,3]].tolist(),C[b[equal,3]].tolist())))
    print({n:g.shape for n,g in sets.items()})
    selection={}
    for n,g in sets.items():
        assert len(g) and not (g[:,:,0]&g[:,:,2]).any() and not (g[:,:,1]&~g[:,:,0]).any()
        selection[n]=np.sort(rng.choice(len(g),min(len(g),128),replace=False)) if n in ['conflict','equal'] else np.arange(len(g))
    np.savez(OUT/'design.npz',**sets)
    np.savez(OUT/'subset.npz',**selection)
    table('design.csv',[dict(panel=n,group=i,arm=j,observed=m,ones=y,queries=q,gpu=int(i in selection[n])) for n,g in sets.items() for i,arms in enumerate(g) for j,(m,y,q) in enumerate(arms)])
    print('design sha256', hashlib.sha256((OUT/'design.csv').read_bytes()).hexdigest())
if __name__=='__main__':main()

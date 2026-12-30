"""Freeze both finite families and their consequences before fitting."""
import itertools, sys, json, hashlib, csv
from pathlib import Path
import numpy as np
import torch
HERE = Path(__file__).resolve().parent
EXP = HERE.parent
ROOT = EXP.parent
OUT = ROOT/'output'/HERE.name
sys.path[:0] = [str(EXP/d) for d in ['functional_elimination_v1','ode1_reach2_v1']]
import experiment as sign
from reach2 import CausalPairedPH, TiedSubwordMultiscalePH
assert hashlib.sha256(Path(sys.modules['reach2'].__file__).read_bytes()).hexdigest() == '3b5069b56aa346d3cba30763b1b5b69c0cd1dc1fa4017c7d33b428b717e71d84'
B, C = sign.BITS, sign.COUNT
def save(name,d):
    (OUT/name).write_text(json.dumps(d,indent=2,default=int),encoding='utf8')
def table(name, rows):
    with (OUT/name).open('w',newline='',encoding='utf8') as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def weights(n):
    return ((np.arange(1<<n)[:,None] >> np.arange(n) & 1)*2-1).astype(np.int8)
def micro():
    # First two signs form the source, last two the current state.
    cell=CausalPairedPH(2,torch.Generator().manual_seed(101)).double()
    x=torch.tensor(sign.X[:,:4],dtype=torch.float64)
    z=torch.tensor(weights(14),dtype=torch.float64)
    p,h,v=z[:,:8].view(-1,2,4),z[:,8:12].view(-1,2,2),z[:,12:]
    cur,src=x[:,2:],x[:,:2]
    def forward(a,b):
        return torch.func.functional_call(cell,{'p.weight':a,'h.weight':b},(cur,src))
    with torch.no_grad():
        out=torch.vmap(forward)(p,h)
        s=(out*v[:,None]).sum(-1)
        # Contract v with H first to eliminate exact cancellations.
        vh=(v[:,:,None]*h).sum(1)
        f=cell.f(torch.cat([cur,src],1)@p.transpose(1,2))
        exact=(cur*v[:,None]).sum(-1)+(f*vh[:,None]).sum(-1)
        torch.testing.assert_close(s,exact,atol=1e-12,rtol=0)
        assert exact[exact!=0].abs().min()>1.e-10
        print('ties',int((exact==0).sum()))
        return (exact.numpy()>0).astype(np.int64)@B
def scan6(f):
    out=[]
    # Accumulate union and intersection for each possible restriction.
    for q in itertools.combinations(range(16),6):
        m=int(B[list(q)].sum())
        labels=((np.arange(64)[:,None]>>np.arange(6))&1)@B[list(q)]
        ordered=np.sort((f&m)*65536+f)
        y=ordered>>16
        idx=np.r_[0,1+np.flatnonzero(np.diff(y))]
        n=np.zeros(64,dtype=int)
        fixed=n.copy()
        yes=n.copy()
        j=(((y[idx,None]>>np.array(q))&1)@(1<<np.arange(6)))
        n[j]=np.diff(np.r_[idx,len(f)])
        yes[j]=np.bitwise_and.reduceat(ordered,idx)&(65535^m)
        fixed[j]=65535^m^(yes[j]^(np.bitwise_or.reduceat(ordered,idx)&(65535^m)))
        out.append(np.column_stack([np.full(64,m),labels,n,fixed,yes]))
    return np.concatenate(out)
def scan8(f):
    hist=np.zeros(9,dtype=int)
    pool=[]
    for q in itertools.combinations(range(16),8):
        m=B[list(q)].sum()
        ordered=np.sort((f&m)*65536+f)
        y=ordered>>16
        idx=np.r_[0,1+np.flatnonzero(np.diff(y))]
        both=idx[np.diff(np.r_[idx,len(f)])==2]
        u,v=ordered[both]&65535,ordered[both+1]&65535
        d=C[u^v]
        hist+=np.bincount(d,minlength=9)
        j=d==6
        if j.any():
            pool.append(np.column_stack([np.full(j.sum(),m),u[j],v[j]]))
    return hist,np.concatenate(pool) if pool else np.empty((0,3),int)
def main():
    OUT.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    info={}
    data=[]
    for name,assign in [('sign',sign.forward(weights(18))),('pfh',micro())]:
        f=np.unique(assign)
        s=scan6(f)
        hist,pool=scan8(f)
        assert (s[:,2].reshape(-1,64).sum(1)==len(f)).all()
        z=s[s[:,2]==20]
        info[name]=dict(functions=len(f),assignments=len(assign),six_with_twenty=np.bincount(C[z[:,3]],minlength=11).tolist(),
                        eight_leaving_two=hist.tolist(),feasible6=int((s[:,2]>0).sum()))
        if name=='sign':
            assert len(f)==2112 and hist[6]==167040 and len(z)==46560 and (C[z[:,3]]==4).sum()==480
        print(name,info[name],flush=True)
        data.append(s)
        np.savez_compressed(OUT/(name+'.npz'),assign=assign.astype('u2'),scan=s.astype('u2'),switch=pool.astype('u2'))
    a,b=data
    assert np.array_equal(a[:,:2],b[:,:2])
    j=(a[:,2]>0)&(b[:,2]>0)
    x,y=a[j,3],b[j,3]
    both=x&y
    diff=both&(a[j,4]^b[j,4])
    info['cross']=dict(common=j.sum(),both_same=C[both^diff].sum(),both_opposite=C[diff].sum(),
        sign_only=C[x&~y].sum(),pfh_only=C[y&~x].sum(),both_open=(10-C[x|y]).sum())
    print(info['cross'])
    save('census.json',info)
if __name__=='__main__':main()

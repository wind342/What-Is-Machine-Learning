"""Recompute every opposing case directly. Check ties on the whole 16-row domain."""
from census import *
def main():
    g=np.load(OUT/'design.npz')['conflict'][:,0]
    a,b=[np.load(OUT/(n+'.npz'))['assign'].astype(int) for n in ('sign','pfh')]
    cell=CausalPairedPH(2,torch.Generator().manual_seed(101)).double()
    # Separate NumPy evaluation of all 14 signs, no vmap or packed census.
    x=sign.X[:,:4].astype(float)
    w=weights(14).astype(float)
    u=x[:,[2,3,0,1]]@w[:,:8].reshape(-1,2,4).transpose(0,2,1)
    for layer in cell.f:
        u=u+1.25*np.tanh(layer.sign.numpy()*u+layer.bias.numpy())
    v=w[:,12:]
    h=w[:,8:12].reshape(-1,2,2)
    margin=(x[:,2:]*v[:,None]).sum(2)+(u*(h*v[:,:,None]).sum(1)[:,None]).sum(2)
    assert np.array_equal((margin>0).astype(int)@B,b)
    assert np.array_equal(a,sign.forward(weights(18)))
    fa,fb,clean=map(np.unique,(a,b,b[(margin!=0).all(1)]))
    rows=[]
    for i,(m,y,q) in enumerate(g):
        x1,x2,x3=[t[(t&m)==y] for t in [fa,fb,clean]]
        assert len(x1) and len(x2) and C[q]==1 and not q&m
        first=int(bool(x1[0]&q))
        assert ((x1&q)==first*q).all() and ((x2&q)==(1-first)*q).all()
        rows.append(dict(group=i,observations=' '.join(f'{j:04b}={int(bool(y&k))}' for j,k in enumerate(B) if m&k),
            question=f'{int(q).bit_length()-1:04b}',sign_count=len(x1),sign_answer=first,
            pfh_count=len(x2),pfh_answer=1-first,tie_free_count=len(x3)))
    table('opposite.csv',rows)
    print('no ties',len(clean),'surviving conflicts',sum(z['tie_free_count']>0 for z in rows))
    print(rows[0])
if __name__=='__main__':main()

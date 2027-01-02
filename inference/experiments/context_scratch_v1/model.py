"""Exact marginalization by sharing identical prefixes, checking against native paths."""
from pathlib import Path
import sys,itertools,math
import numpy as np
import torch
from torch.nn import functional as F
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
BASE=HERE.parent/'implicit_context_v1'
OUT=HERE.parents[1]/'output'/HERE.name
sys.path.insert(0,str(BASE))
from streams import testset,SEEDS,ARCHS,N,K,check
from train import reach2,GrokTransformer,nonzero,digest

MASK,BLANK,ZERO,ONE=range(K,K+4)
VOC=K+4
MODES=('direct','blank1','free1','blank2','free2','blank4','free4')
STEPS=3072
BATCH=96


def make(arch,seed):
    torch.manual_seed(seed)
    if arch=='reach2':
        with patch.object(reach2.DenseMap,'__init__',nonzero):
            m=reach2.TiedSubwordMultiscalePH(vocab_size=VOC,width=160,levels=12,seed=seed)
        assert all(c.h.weight.count_nonzero()==160**2 for c in m.cells)
        return m
    assert arch=='transformer'
    return GrokTransformer(vocab_size=VOC,max_context_len=16)


def pools():
    return [testset(k,'train') for k in (4,5)]+list(check()[:2])+[testset(6,'transfer')]


def order(seed):
    rng=np.random.default_rng(seed)
    both=[]
    for k in (4,5):
        n=len(testset(k,'train'))
        size=STEPS*BATCH//2
        perm=np.concatenate([rng.permutation(n) for _ in range(math.ceil(size/n))])[:size]
        assert len(np.unique(perm))==n
        both.append(perm.reshape(STEPS,-1))
    both[1]+=len(testset(4,'train'))
    return np.concatenate(both,axis=1)


def masked(x,context):
    if context=='full':
        return x
    assert context=='short'
    t=x.clone()
    t[:,:6]=MASK
    return t


def length(mode):
    return 0 if mode=='direct' else int(mode[-1])


def codes(n,device):
    return torch.tensor(list(itertools.product([ZERO,ONE],repeat=n)),device=device,dtype=torch.long)


class Plan:
    def __init__(self,mode,device):
        self.n=n=length(mode)
        self.free=mode.startswith('free')
        if not self.free:
            return
        self.code=codes(n,device)
        self.tail=torch.cat([codes(i,device)[:,-1] for i in range(1,n+1)])
        # Each row contains the path to one node. Same-depth siblings are invisible.
        paths=[list(range(j+1)) for j in range(N)]
        for h in range(1,n+1):
            for j in range(2**h):
                paths.append(paths[N-2+2**(h-1)+j//2]+[len(paths)])
        self.pos=torch.tensor([len(p)-1 for p in paths],device=device)
        self.causal=torch.tensor([[j in p for j in range(len(paths))] for p in paths],device=device)
        self.prev=[torch.tensor([p[-d-1] if len(p)>d else 0 for p in paths],device=device)
                   for d in (1,2,4,8)]
        self.idx=torch.tensor([p[N-1:-1] for p in paths[-2**n:]],device=device)

    def tree(self,m,x):
        z=m.embedding(torch.cat([x,self.tail.expand(len(x),-1)],1))
        if hasattr(m,'cells'):
            for i,src in enumerate(self.prev):
                updated=m.cells[i](z,z.index_select(1,src))
                z=torch.where((self.pos>=2**i)[None,:,None],updated,z)
            return F.linear(z,m.embedding.weight,m.output_bias)
        z=z+m.position_encoding.index_select(0,self.pos)
        for blk in m.blocks:
            a=blk.attention
            def proj(p):
                return p(z).unflatten(-1,(a.n_heads,a.d_key)).transpose(1,2)
            r=F.scaled_dot_product_attention(proj(a.wq),proj(a.wk),proj(a.wv),attn_mask=self.causal)
            z=blk.attention_norm(z+a.wo(r.transpose(1,2).flatten(2)))
            z=blk.ffn_norm(z+blk.ffn(z))
        return m.output(z)

    def loss(self,m,x,y):
        if not self.free:
            if self.n:
                x=torch.cat((x,x.new_full((len(x),self.n),BLANK)),dim=1)
            return F.cross_entropy(m(x)[:,-1,:K],y)
        z=self.tree(m,x)
        write=z[:,self.idx,ZERO:].log_softmax(-1)
        logp=write.gather(-1,(self.code-ZERO)[None,:,:,None].expand(len(x),-1,-1,1)).squeeze(-1).sum(-1)
        answer=z[:,-len(self.code):,:K].log_softmax(-1).gather(-1,y[:,None,None].expand(-1,len(self.code),1)).squeeze(-1)
        return -(logp+answer).logsumexp(1).mean()


@torch.no_grad()
def greedy(m,x,mode):
    for j in range(length(mode)):
        z=(m(x)[:,-1,ZERO:].argmax(1,keepdim=True)+ZERO if mode.startswith('free')
           else x.new_full((len(x),1),BLANK))
        x=torch.cat([x,z],1)
    return m(x)[:,-1,:K].argmax(1),x[:,N:]


def preflight():
    torch.set_num_threads(2)
    a,b,p=check()
    assert len(p)==396 and np.array_equal(a[p[:,0],6:N],b[p[:,1],6:N])
    data=pools()
    t=np.vstack(data[:2])
    for seed in SEEDS:
        assert order(seed).shape==(STEPS,BATCH)
    print(t[0],t[len(data[0])])
    for arch in ARCHS:
        m=make(arch,101).double()
        for n in (1,2,4):
            plan=Plan(f'free{n}','cpu')
            x=torch.tensor(np.vstack([t[:2],t[-2:]])[:,:N],dtype=torch.long)
            y=torch.tensor([1,4,5,6])
            v=plan.loss(m,x,y)
            v.backward()
            saved=torch.cat([k.grad.flatten() for k in m.parameters() if k.grad is not None])
            m.zero_grad(set_to_none=True)
            allz=[]
            for c in plan.code:
                z=m(torch.cat([x,c.expand(len(x),-1)],1))
                w=sum(z[:,N-1+j,ZERO:].log_softmax(-1)[:,c[j]-ZERO] for j in range(n))
                allz.append(w+z[:,-1,:K].log_softmax(-1).gather(1,y[:,None]).flatten())
            loss=-torch.stack(allz,1).logsumexp(1).mean()
            loss.backward()
            alt=torch.cat([k.grad.flatten() for k in m.parameters() if k.grad is not None])
            diff=(saved-alt).norm()/alt.norm()
            print(arch,n,float(diff))
            assert abs((loss-v).item())<1e-9 and diff<1e-9
            m.zero_grad(set_to_none=True)


if __name__=='__main__':
    preflight()

"""Directional transport on causal prefixes. Neither mode reads endpoint labels."""
from pathlib import Path
import sys
import math
import torch
import torch.nn.functional as F
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=ROOT/'output'/HERE.name
sys.path.insert(0,str(HERE.parent/'rule30_full_v1'))
from train import Bits,build

CASES={'reach2_A':4, 'reach2_B':64, 'transformer_A':40, 'transformer_B':64}


def checkpoint(case):
    arch,arm=case.split('_')
    folder='rule30_full_v1' if arm=='A' else 'rule30_one_bit_v1/endpoint'
    return ROOT/'output'/folder/'bits'/arch/f'epoch{CASES[case]}.pt'


def load(case,device='cuda'):
    model=build(case.split('_')[0],Bits())
    model.load_state_dict(torch.load(checkpoint(case),map_location='cpu',weights_only=True))
    return model.requires_grad_(False).eval().to(device)


def norm(x,d,module,local):
    z=x-x.mean(-1,keepdim=True)
    dz=d-d.mean(-1,keepdim=True)
    s=(z.square().mean(-1,keepdim=True)+module.eps).sqrt()
    u=z/s
    if local:
        dsq=((2*z+dz)*dz).mean(-1,keepdim=True)
        t=((z+dz).square().mean(-1,keepdim=True)+module.eps).sqrt()
        du=(dz-u*(dsq/(s+t)))/t
    else:
        du=(dz-u*(u*dz).mean(-1,keepdim=True))/s
    return module.weight*u+module.bias,module.weight*du


def rectify(x,d,local):
    if not local:
        return x.relu(),d*(x>0)
    # Signed length of the part of the preactivation segment above zero.
    end=x+d
    delta=torch.where(x>0,torch.where(end>=0,d,-x),end.clamp_min(0))
    return x.relu(),delta


def probabilities(x,d,local):
    p=x.softmax(-1)
    if not local:
        return p,p*(d-(p*d).sum(-1,keepdim=True))
    # Subtract row shifts (softmax gauge), integrate exp then the normalization.
    a=x-x.amax(-1,keepdim=True)
    b=x+d
    b=b-b.amax(-1,keepdim=True)
    u,v=a.exp(),b.exp()
    # Masked entries give exp(-infinity)=0 at both endpoints.
    diff=torch.where(torch.isfinite(a),b-a,0.)
    de=torch.where(diff>0,-v*torch.expm1(-diff.clamp_min(0)),u*torch.expm1(diff.clamp_max(0)))
    return p,(de-p*de.sum(-1,keepdim=True))/v.sum(-1,keepdim=True)


def attention(x,d,m,cache,local):
    def heads(t):
        return t.reshape(t.shape[0],t.shape[1],m.n_heads,m.d_key).transpose(1,2)
    def join(y):
        return y.transpose(1,2).flatten(2)
    q,k,v=[heads(layer(x)) for layer in [m.wq,m.wk,m.wv]]
    dq,dk,dv=[heads(layer(d)) for layer in [m.wq,m.wk,m.wv]]
    if cache is not None:
        k,dk,v,dv=[torch.cat((old,new),dim=2) for old,new in zip(cache,(k,dk,v,dv))]
    a=(q @ k.transpose(-2,-1))/math.sqrt(m.d_key)
    da=(dq @ (k+dk if local else k).transpose(-2,-1) + q @ dk.transpose(-2,-1))/math.sqrt(m.d_key)
    if cache is None:
        mask=torch.ones(a.shape[-2:],device=x.device,dtype=torch.bool).triu(1)
        a=a.masked_fill(mask,-torch.inf)
    p,dp=probabilities(a,da,local)
    return m.wo(join(p@v)),m.wo(join(dp@(v+dv if local else v)+p@dv)),(k,dk,v,dv)


def transformer(model,x,d,local,cache,pos):
    x=x+model.position_encoding[pos:pos+x.shape[1]]
    past=[]
    for i,block in enumerate(model.blocks):
        y,dy,c=attention(x,d,block.attention,None if not cache else cache[i],local)
        past.append(c)
        x,d=norm(x+y,d+dy,block.attention_norm,local)
        f,g=block.ffn[0],block.ffn[2]
        y,dy=rectify(f(x),f(d),local)
        x,d=norm(x+g(y),d+g(dy),block.ffn_norm,local)
    return model.output(x[:,-1]),model.output(d[:,-1]),past


def reach(model,x,d,local,cache,pos):
    past=[]
    for i,cell in enumerate(model.cells[:5]):
        delay=1<<i
        if cache:
            hx,hd=cache[i]
            past.append((torch.cat([hx[:,1:],x],1),torch.cat([hd[:,1:],d],1)))
            sx,sd=hx[:,:1],hd[:,:1]
        else:
            past.append((x[:,-delay:],d[:,-delay:]))
            sx=F.pad(x[:,:-delay],(0,0,delay,0))
            sd=F.pad(d[:,:-delay],(0,0,delay,0))
        z=cell.p(torch.cat([x,sx],-1))
        dz=cell.p(torch.cat([d,sd],-1))
        for sep in cell.f:
            w=sep.sign*z+sep.bias
            dw=sep.sign*dz
            h=w.tanh()
            if local:
                # Integral of sech^2 along [w,w+dw], computed stably.
                u=(w+dw).tanh()
                dh=torch.where(dw.abs()<1,dw.tanh()*(1-h*u),u-h)
            else:
                dh=dw*(1-h*h)
            z,dz=z+1.25*h,dz+1.25*dh
        y,dy=cell.h(z),cell.h(dz)
        if not cache:
            y[:,:delay]=0
            dy[:,:delay]=0
        x,d=x+y,d+dy
    return (F.linear(x[:,-1],model.embedding.weight,model.output_bias),
            F.linear(d[:,-1],model.embedding.weight),past)


class Path:
    def __init__(self,model,nodes,*,fp64=False):
        self.local=nodes==0
        self.model=model.double() if self.local or fp64 else model.float()
        self.fn=reach if hasattr(model,'cells') else transformer
        self.w=model.embedding.weight
        self.base=(self.w[0]+self.w[1])/2
        if not self.local:
            t,a=np.polynomial.legendre.leggauss(nodes)
            self.t=self.w.new_tensor((1+t)*.5).view(-1,1,1,1)
            self.a=self.w.new_tensor(a*.5).view(-1,1,1)
            # Only the 16 reference scores. No endpoint prompt or answer in this pass.
            anchor=self.base.expand(1,32,-1).clone()
            anchor[:,16]=self.w[2]
            self.reference=[]
            past=None
            for j in range(16):
                v=anchor[:,0 if j==0 else 16+j:17+j]
                y,_,past=self.fn(model,v,torch.zeros_like(v),False,past,0 if j==0 else 16+j)
                self.reference.append(y)

    def decode(self,inputs):
        tokens=F.pad(inputs,(0,1),value=2)
        past=None
        seq=[]
        for j in range(16):
            pos=0 if j==0 else 16+j
            b=self.base.expand(1,tokens.shape[1],-1)
            if j==0:
                b=torch.cat((b[:,:16],self.w[2].view(1,1,-1)),dim=1)
            d=self.w[tokens]-b
            if self.local:
                y,delta,past=self.fn(self.model,b,d,True,past,pos)
                score=y+delta
            else:
                x=(b+self.t*d).flatten(0,1)
                dx=d.expand(len(self.t),-1,-1,-1).flatten(0,1)
                _,tangent,past=self.fn(self.model,x,dx,False,past,pos)
                score=self.reference[j]+(self.a*tangent.reshape(len(self.t),len(inputs),3)).sum(0)
            seq.append(score)
            tokens=score.argmax(-1,keepdim=True)
        return torch.stack(seq,dim=1)

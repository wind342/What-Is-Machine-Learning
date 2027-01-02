"""Batch-one FP32 greedy decode with caches. Verify against the full 4096 positions."""
import time
import numpy as np
import torch
from torch.nn import functional as F
from networks import D,L


def rotate(net,x,i):
    u,v=x.chunk(2,-1)
    c,s=net.cos[i],net.sin[i]
    return torch.cat((u*c-v*s,v*c+u*s),-1)


def prefill(net,ids):
    x=net.embedding(ids)
    n=ids.shape[1]
    cache=[]
    if hasattr(net,'cells'):
        for i,cell in enumerate(net.cells):
            lag=1<<i
            assert n>=lag
            cache.append(x[:,-lag:].clone().roll(n%lag,1))
            x=torch.cat([x[:,:lag],cell(x[:,lag:],x[:,:-lag])],dim=1)
    else:
        for block in net.blocks:
            q,k,v=block.qkv(block.norm(x)).view(1,n,3,3,32).permute(2,0,3,1,4).unbind()
            q=rotate(net,q,slice(n))
            k=rotate(net,k,slice(n))
            cache.append(torch.stack([F.pad(t,(0,0,0,L-n)) for t in (k,v)]))
            a=F.scaled_dot_product_attention(q,k,v,is_causal=True)
            x=x+block.out(a.transpose(1,2).reshape_as(x))
            x=x+block.ff(x)
        x=net.norm(x)
    return cache,F.linear(x[:,-1:],net.embedding.weight,net.output_bias)


def single(net,cache,tok,n):
    x=net.embedding(tok)
    if hasattr(net,'cells'):
        for i,cell in enumerate(net.cells):
            j=n%(1<<i)
            slot=cache[i][:,j:j+1]
            y=cell(x,slot)
            slot.copy_(x)
            x=y
    else:
        for block,buf in zip(net.blocks,cache):
            q,k,v=block.qkv(block.norm(x)).view(1,1,3,3,32).permute(2,0,3,1,4).unbind()
            q=rotate(net,q,n)
            buf[0,:,:,n:n+1].copy_(rotate(net,k,n))
            buf[1,:,:,n:n+1].copy_(v)
            a=F.scaled_dot_product_attention(q,buf[0,:,:,:n+1],buf[1,:,:,:n+1])
            x=x+block.out(a.reshape(1,1,D))
            x=x+block.ff(x)
        x=net.norm(x)
    return F.linear(x,net.embedding.weight,net.output_bias)


@torch.inference_mode()
def measure(net,ids):
    net.eval()
    assert ids.shape==(1,L)
    n=L-256
    ref=net(ids)[:,n-1:]
    buf,z=prefill(net,ids[:,:n])
    seq=[z]
    for i in range(n,L):
        seq.append(single(net,buf,ids[:,i:i+1],i))
    got=torch.cat(seq,1)
    err=float((got-ref).abs().max())
    torch.testing.assert_close(got,ref,atol=1e-3,rtol=1e-4)
    rates=[]
    for _ in range(3):
        buf,z=prefill(net,ids[:,:n])
        torch.cuda.synchronize()
        start=time.perf_counter()
        for i in range(n,L):
            z=single(net,buf,z.argmax(-1),i)
        torch.cuda.synchronize()
        rates.append((L-n)/(time.perf_counter()-start))
    return dict(cache_bytes=sum(t.numel()*t.element_size() for t in buf),
                max_logit_diff=err,decode_tok_s=float(np.median(rates)))

"""Run numerical and analytic path integrals on all 16-bit inputs."""
import argparse
import time
import numpy as np
import torch
from path import OUT,CASES,Path,load


def probe(case):
    model=load(case).double()
    op=Path(model,0)
    ids=(torch.arange(64,device='cuda').view(2,32)*7%11>5).long()
    ids[:,16]=2
    b=op.base.expand(1,32,-1).clone()
    b[:,16]=op.w[2]
    dx=op.w[ids]-b
    x=(b+.673*dx).detach().requires_grad_(True)
    # Use the original forward pass with a temporary embedding replacement.
    hook=model.embedding.register_forward_hook(lambda mod,inputs,output:x)
    y=model(ids)[:,-1]
    hook.remove()
    ref=torch.stack([(torch.autograd.grad(y[:,i].sum(),x,retain_graph=True)[0]*dx).sum((1,2))
                     for i in range(3)],1)
    z,dz,_=op.fn(model,x,dx,False,None,0)
    torch.testing.assert_close(y,z,atol=1e-8,rtol=1e-8)
    torch.testing.assert_close(ref,dz,atol=1e-8,rtol=1e-8)
    # Test a full causal prefix against the original model at every output.
    pred=op.decode(ids[:,:16])
    greedy=torch.cat((ids[:,:17],pred[:,:-1].argmax(-1)),1)
    direct=model(greedy)[:,16:]
    torch.testing.assert_close(pred,direct,atol=1e-7,rtol=1e-8)
    print(case,'autograd JVP check',float((ref-dz).abs().max().detach()),
          'cache',float((pred-direct).abs().max()),flush=True)


@torch.no_grad()
def run(case,nodes):
    out=OUT/case
    out.mkdir(parents=True,exist_ok=True)
    dest=out/('layer.npy' if not nodes else f'gl{nodes}.npy')
    if dest.exists():
        raise FileExistsError(dest)
    batch=512 if not nodes else 4096//(1<<(nodes-1).bit_length())
    assert 65536%batch==0
    op=Path(load(case),nodes)
    x=(torch.arange(65536,device='cuda')[:,None]>>torch.arange(16,device='cuda'))&1
    inp=x[:batch].clone()
    pool=torch.empty((65536,16,3),device='cuda',dtype=op.w.dtype)
    tm=time.perf_counter()
    for _ in range(2):
        op.decode(inp)
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=torch.cuda.current_stream()):
        score=op.decode(inp)
    for i in range(0,len(x),batch):
        inp.copy_(x[i:i+batch])
        graph.replay()
        pool[i:i+batch].copy_(score)
        if i==0 or i%16384==0:
            torch.cuda.synchronize()
            print(case,dest.name,i,round(time.perf_counter()-tm,2),flush=True)
    results=pool.cpu().numpy()
    assert np.isfinite(results).all()
    with dest.open('xb') as f:
        np.save(f,results)
    print('Finished',case,dest.name,round(time.perf_counter()-tm,2),'seconds',flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--check',action='store_true')
    cli.add_argument('--nodes',type=int,nargs='+',default=[12,0])
    cli.add_argument('--cases',nargs='+',default=list(CASES))
    args=cli.parse_args()
    torch.set_num_threads(2)
    with torch.cuda.stream(torch.cuda.Stream()):
        for c in args.cases:
            if args.check:
                probe(c)
            else:
                for n in args.nodes:
                    run(c,n)

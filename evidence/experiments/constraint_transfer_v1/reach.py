"""Unmodified Reach2, batched independent Adam fits. No labels enter queries."""
from census import *
import time
from torch.func import functional_call, vmap
S=16
STEPS=96
BLOCK=32
LR=.002
DEV='cuda'
def main():
    start=time.time()
    torch.set_num_threads(2)
    assert torch.cuda.is_available()
    print(torch.cuda.get_device_name(),torch.__version__,flush=True)
    sets=np.load(OUT/'design.npz')
    sel=np.load(OUT/'subset.npz')
    tokens=np.column_stack([(sign.X[:,:4].astype(int)+1)//2,np.full(16,2)])
    assert (tokens[:,:4]@[8,4,2,1]==np.arange(16)).all()
    x=torch.tensor(tokens,device=DEV)
    seeds=list(range(101,101+S))
    models=[TiedSubwordMultiscalePH(vocab_size=3,width=96,levels=12,seed=s) for s in seeds]
    model=models[0]
    def active(key):
        return not key.startswith('cells.') or int(key.split('.')[1])<3
    def stack(buffers=False):
        entries=[dict(m.named_buffers() if buffers else m.named_parameters()) for m in models]
        return {k:torch.stack([d[k].detach() for d in entries]).to(DEV).repeat(BLOCK,*([1]*v.ndim))
                for k,v in entries[0].items() if active(k)}
    init,buf=stack(),stack(True)
    p={k:torch.nn.Parameter(v.clone()) for k,v in init.items()}
    def apply(params,buffers,queries):
        return functional_call(model,(params,buffers),(queries,))[:,-1,:2]
    forward=vmap(apply)
    opt=torch.optim.Adam(p.values(),lr=LR,capturable=True,fused=True)
    pred={}
    print('active params',sum(v[0].numel() for v in p.values()),flush=True)
    # Capture with dummy tensors, reset every parameter and moment before each block.
    for k in (6,9):
        panels={n:g[sel[n]].reshape(-1,3) for n,g in sets.items() if C[g[0,0,0]]==k}
        design=np.concatenate(list(panels.values()))
        indices=np.where((design[:,0,None]&B)>0)[1].reshape(-1,k)
        labels=(design[:,1,None]>>indices)&1
        assert (C[design[:,0]]==k).all()
        assert not (design[:,0]&design[:,2]).any()
        data=x[torch.tensor(indices,device=DEV)]
        targets=torch.tensor(labels,device=DEV)
        inputs=data[:BLOCK].repeat_interleave(S,0)
        y=targets[:BLOCK].repeat_interleave(S,0)
        def step():
            opt.zero_grad(set_to_none=True)
            logits=forward(p,buf,inputs)
            loss=torch.nn.functional.cross_entropy(logits.flatten(0,1),y.flatten(),reduction='sum')/k
            loss.backward()
            opt.step()
        for _ in range(4): step()
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,stream=torch.cuda.current_stream()):
            step()
        allpred=[]
        for i in range(0,len(design),BLOCK):
            n=min(len(design)-i,BLOCK)
            with torch.no_grad():
                inputs[:n*S].copy_(data[i:i+n].repeat_interleave(S,0))
                y[:n*S].copy_(targets[i:i+n].repeat_interleave(S,0))
                for key,param in p.items():
                    param.copy_(init[key])
                    for t in opt.state[param].values(): t.zero_()
            for _ in range(STEPS): graph.replay()
            with torch.no_grad():
                z=forward(p,buf,x.expand(BLOCK*S,-1,-1))
                if not i:
                    assert int(opt.state[p['output_bias']]['step'].item())==STEPS
                    for j in range(S):
                        state={name:v[j] for name,v in p.items()}
                        models[j].load_state_dict(state,strict=False)
                        one=models[j].to(DEV)(x)[:,-1,:2]
                        torch.testing.assert_close(z[j],one,atol=1e-3,rtol=1.e-3)
                        assert torch.equal(z[j].argmax(-1),one.argmax(-1))
                        models[j].cpu()
                    assert all(not torch.equal(v[0],init[key][0]) for key,v in p.items())
                assert torch.isfinite(z).all()
                allpred.append((z.argmax(-1).cpu().numpy()@B).reshape(BLOCK,S)[:n])
            if i%(BLOCK*10)==0:print(k,i,len(design),round(time.time()-start,1),flush=True)
        del graph
        allpred=np.vstack(allpred)
        for name,g in panels.items():
            r,allpred=allpred[:len(g)],allpred[len(g):]
            ok=(r&g[:,0,None])==g[:,1,None]
            print(name,ok.sum(),ok.size,flush=True)
            pred[name]=r.reshape(len(sel[name]),-1,S).astype('u2')
        np.savez_compressed(OUT/'reach.npz',**pred)
    save('reach_meta.json',dict(seeds=seeds,steps=STEPS,lr=LR,width=96,active=sum(v[0].numel() for v in p.values()),
        torch=torch.__version__,gpu=torch.cuda.get_device_name(),seconds=time.time()-start))
if __name__=='__main__':
    with torch.cuda.stream(torch.cuda.Stream()):main()

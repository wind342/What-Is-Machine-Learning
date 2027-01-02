"""A: direct. B: hard autonomous drafts. C: taught steps. D: first step only."""
import argparse, hashlib, json, math, time
import numpy as np
import torch
from torch.nn import functional as F
from data import ROOT,HERE,HORIZONS,BATCH,M,STEPS,dataset,examples,compose
from experiments.grokking_relational_overlap_v1.model import GrokTransformer
from experiments.ode1_reach2_v1.reach2 import TiedSubwordMultiscalePH

OUT=ROOT/'output'/HERE.name
ARCHS=('reach2','transformer')

def build(arch,seed):
    torch.manual_seed(seed)
    if arch=='reach2':
        return TiedSubwordMultiscalePH(vocab_size=3,width=160,levels=12,seed=seed)
    assert arch=='transformer'
    return GrokTransformer(vocab_size=3,max_context_len=32)

def digest(model):
    h=hashlib.sha256()
    for v in model.state_dict().values():
        h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()

def call(net,x,p=None):
    # A call never receives any answer bits. In B the discrete forward
    # embedding is exact. Only the gradient into the previous call uses p.
    ids=torch.cat((x,torch.full_like(x,2)),dim=1)
    if p is None:
        y=net(ids)
    else:
        def link(module,inputs,output):
            v=module.weight[1]-module.weight[0]
            gap=(p-p.detach()).unsqueeze(-1)
            return torch.cat((output[:,:16]+gap*v,output[:,16:]),dim=1)
        handle=net.embedding.register_forward_hook(link)
        try:
            y=net(ids)
        finally:
            handle.remove()
    return y[:,16:,1].float()-y[:,16:,0].float()

def objective(net,batch,times):
    x=batch[:,0]
    p=None
    for t in range(times):
        logits=call(net,x,p)
        if t+1<times:
            p=logits.sigmoid()
            x=(logits>0).long()
    return F.binary_cross_entropy_with_logits(logits,batch[:,1].float())

@torch.no_grad()
def decoded(net,bits):
    net.eval()
    pred=torch.cat([(call(net,x)>0).long() for x in bits.split(1024)]).cpu().numpy()
    net.train()
    return (pred@(1<<np.arange(16))).astype(np.uint16)

def fit(arch,seed,arm,k,bank,extra,steps):
    bits,seq,train,test=bank
    dest=OUT/f'{arch}_{seed}_{arm}{k}{extra}'
    if (dest/'log.json').is_file():
        return
    dest.mkdir(exist_ok=False,parents=True)
    ids=train[:M//k] if arm=='C' and extra!='_all' else train
    pairs=examples(seq,ids,arm,k)
    times=k if arm=='B' else 1
    size=BATCH//times
    assert len(pairs)%size==0 and steps*size%len(pairs)==0
    net=build(arch,seed)
    init=digest(net)
    net.cuda()
    all_bits=torch.tensor(bits,device='cuda',dtype=torch.long)
    rows=all_bits[torch.tensor(pairs,device='cuda',dtype=torch.long)]
    rate=torch.tensor(.001/32,device='cuda')
    opt=torch.optim.Adam(net.parameters(),lr=rate,betas=(.9,.98),capturable=True,fused=True)
    batch=rows[:size].clone()
    loss_sum=torch.zeros((),device='cuda')
    rng=np.random.default_rng(seed)
    indices=np.stack([rng.permutation(len(rows)) for _ in range(steps*size//len(rows))])
    order=torch.tensor(indices.reshape(steps,size),dtype=torch.long,device='cuda')
    schedule=[.001*min(1.,i/32)*(.52+.48*math.cos(math.pi*max(0.,(i/steps-.72)/.28))) for i in range(1,steps+1)]
    lrs=torch.tensor(schedule,device='cuda')
    def update():
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
            loss=objective(net,batch,times)
        loss.backward()
        opt.step()
        loss_sum.add_(loss.detach())
    g=torch.cuda.CUDAGraph()
    hist=[]
    last=0
    torch.cuda.synchronize()
    start=time.perf_counter()
    for j in range(steps):
        batch.copy_(rows[order[j]])
        rate.copy_(lrs[j])
        if j<8:
            update()
        else:
            if j==8:
                with torch.cuda.graph(g,stream=torch.cuda.current_stream()):
                    update()
            g.replay()
        i=j+1
        if i in (64,128,256,512,1024,steps) or i%2048==0:
            assert all(int(s['step'].item())==i for s in opt.state.values())
            avg=loss_sum.item()/(i-last)
            assert math.isfinite(avg)
            loss_sum.zero_()
            with torch.no_grad():
                probe=rows[:512,0]
                for _ in range(times):
                    probe=(call(net,probe)>0).long()
                trained=int((probe==rows[:512,1]).all(1).sum())
            hist.append([i,avg,trained])
            last=i
    torch.cuda.synchronize()
    seconds=time.perf_counter()-start
    pred=decoded(net,all_bits)
    pred_k=compose(pred,k if arm!='A' else 1)
    scores=[int((pred_k[ix]==seq[ix,k]).sum()) for ix in (ids,test,np.arange(len(bits)))]
    rec=dict(arch=arch,seed=seed,arm=arm,k=k,extra=extra,init=init,steps=steps,rows=len(rows),
             unique_inputs=len(np.unique(pairs[:,0])),starts=len(ids),calls=steps*BATCH,labels=steps*size,
             active=sum(p.numel() for p in opt.state),history=hist,seconds=seconds,
             final_rate=rate.item(),train_held_full=scores)
    torch.save(net.state_dict(),dest/'net.pt')
    np.save(dest/'map.npy',pred)
    (dest/'log.json').write_text(json.dumps(rec,indent=2))
    print(dest.name,scores,'loss',round(avg,5),'time',round(seconds,2),flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,default=101)
    p.add_argument('--arms',default='DACB')
    p.add_argument('--horizons',type=int,nargs='+',default=HORIZONS)
    p.add_argument('--arch',choices=ARCHS,nargs='+',default=ARCHS)
    p.add_argument('--extra',default='',choices=['','_all','_long'])
    args=p.parse_args()
    assert all(c in 'ABCD' for c in args.arms)
    if args.extra=='_all':
        assert args.arms=='C'
    torch.set_num_threads(2)
    bank=dataset()
    print(torch.cuda.get_device_name(),torch.__version__,flush=True)
    with torch.cuda.stream(torch.cuda.Stream()):
        for arm in args.arms:
            for k in ([1] if arm=='D' else args.horizons):
                for arch in args.arch:
                    fit(arch,args.seed,arm,k,bank,args.extra,STEPS*(2 if args.extra=='_long' else 1))

if __name__=='__main__':
    main()

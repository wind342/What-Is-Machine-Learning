"""Fit both causal models to entire streams. No targets beyond the normal token shift."""
import sys, time, hashlib, csv, math
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import torch.nn.functional as F
from streams import K, N, SEEDS, ARCHS, ARMS, BATCH, STEPS, testset, check, corpus

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=ROOT/'output'/HERE.name
sys.path.insert(0,str(ROOT))
from experiments.grokking_relational_overlap_v1.model import GrokTransformer
from experiments.ode1_reach2_v1 import reach2

init=reach2.DenseMap.__init__
def nonzero(self,in_width,out_width,generator,*,zero_output):
    init(self,in_width,out_width,generator,zero_output=False)


def build(arch,seed):
    torch.manual_seed(seed)
    if arch=='reach2':
        with patch.object(reach2.DenseMap,'__init__',nonzero):
            net=reach2.TiedSubwordMultiscalePH(vocab_size=K,width=160,levels=12,seed=seed)
        assert all(c.h.weight.count_nonzero()==160**2 for c in net.cells)
    else:
        assert arch=='transformer'
        net=GrokTransformer(vocab_size=K,max_context_len=16)
    return net


def digest(net):
    h=hashlib.sha256()
    for t in net.state_dict().values():
        h.update(t.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def fit(arch,seed,arm,data,tests,rates,w):
    net=build(arch,seed)
    init_hash=digest(net)
    stream_hash=hashlib.sha256(data.tobytes()).hexdigest()
    net.cuda()
    stream=torch.as_tensor(data,device='cuda').long()
    batch=stream[0].clone()
    lr=rates[0].clone()
    opt=torch.optim.Adam(net.parameters(),lr=lr,betas=(.9,.98),weight_decay=0.,
                         fused=True,capturable=True)
    total=torch.zeros((),device='cuda')
    def step():
        opt.zero_grad(set_to_none=True)
        logits=net(batch[:,:-1])
        ce=F.cross_entropy(logits.reshape(-1,K),batch[:,1:].reshape(-1))
        ce.backward()
        opt.step()
        total.add_(ce.detach())
    @torch.no_grad()
    def assess(t,elapsed):
        net.eval()
        row=[arch,seed,arm,t,float(lr),float(total)/elapsed if t else 0.]
        total.zero_()
        for a in tests:
            z=torch.cat([net(b[:,:-1])[:,N-1] for b in a.split(512)])
            row.extend([int((z.argmax(-1)==a[:,N]).sum()),len(a)])
        assert math.isfinite(row[5])
        w.writerow(row+[init_hash,stream_hash])
        net.train()
        if t in (1000,4000):
            print(arch,seed,arm,t,round(row[5],4),'train4,5 held4,5',
                  *[round(row[i]/row[i+1],4) for i in range(6,14,2)],flush=True)
    assess(0,1)
    g=torch.cuda.CUDAGraph()
    last=0
    for t in range(1,STEPS+1):
        batch.copy_(stream[t-1])
        lr.copy_(rates[t-1])
        if t<=5:
            step()
        else:
            if t==6:
                with torch.cuda.graph(g):
                    step()
            g.replay()
        if t in (100,400,1000,2000,3000,4000):
            assert {v['step'].item() for v in opt.state.values()}=={t}
            assert abs(float(lr)-float(rates[t-1]))<1e-8
            assess(t,t-last)
            last=t
    torch.save(net.state_dict(),OUT/f'{arch}_{seed}_{arm}.pt')


def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    check()
    print(torch.__version__,torch.cuda.get_device_name(),flush=True)
    OUT.mkdir(exist_ok=False,parents=True)
    rates=torch.tensor([.001*t/100 if t<=100 else .00055+.00045*math.cos(math.pi*(t-100)/(STEPS-100))
                        for t in range(1,STEPS+1)],device='cuda')
    tests=[torch.as_tensor(testset(k,s),device='cuda').long() for s in ('train','held') for k in (4,5)]
    start=time.perf_counter()
    worker=torch.cuda.Stream()
    worker.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(worker), (HERE/'learning.csv').open('x',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('arch seed arm step lr mean_train_nll train4 ntrain4 train5 ntrain5 held4 nheld4 held5 nheld5 init corpus'.split())
        for seed in SEEDS:
            data=corpus(seed)
            for arm in ('C','B','A'):
                for arch in ARCHS:
                    fit(arch,seed,arm,data[arm],tests,rates,w)
                    f.flush()
                    print('elapsed',round(time.perf_counter()-start,2),flush=True)


if __name__=='__main__':
    main()

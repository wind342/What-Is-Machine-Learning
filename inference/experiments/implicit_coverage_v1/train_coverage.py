"""Reuse both parent implementations and the full next-site objective."""
import argparse, csv, math, sys, time
from pathlib import Path
from itertools import product
from unittest.mock import patch
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
OUT=HERE.parents[1]/'output'/HERE.name
PARENT=HERE.parent/'implicit_context_v1'
sys.path.insert(0,str(PARENT))
from streams import K, N, SEEDS, ARCHS, BATCH, STEPS, paths, testset, check, partition
import train as parent

def code(d):
    return (d.astype(np.int64)%K) @ (K**np.arange(d.shape[-1]))

def pool(k, r):
    tr,te=partition(k)
    if r==2:
        return tr
    v=np.array(list(product([i for i in range(-r,r+1) if i],repeat=k)))
    keep=~np.isin(code(v),code(te))
    for j in range(1,k):
        keep &= (np.roll(v,j,axis=1)!=v).any(1)
    assert np.isin(code(tr),code(v[keep])).all()
    return v[keep]

def build(seed, r):
    rng=np.random.default_rng(1000+seed)
    bs, cs=[], []
    per=BATCH//(2*K)
    for k in (4,5):
        bank=pool(k,r)
        u=bank[rng.integers(len(bank),size=(STEPS,per))]
        assert not np.isin(code(u),code(partition(k)[1])).any()
        c=u[:,:,np.arange(16)%k]
        b=c.copy()
        for t in range(k,16,k):
            idx=rng.random((STEPS,per)).argsort(1)
            b[:,:,t:t+k]=c[np.arange(STEPS)[:,None],idx,t:t+k]
        bs.append(b)
        cs.append(c)
    b,c=[np.concatenate(v,axis=1) for v in (bs,cs)]
    assert np.array_equal(np.sort(b,axis=1),np.sort(c,axis=1))
    return {'B':b,'C':c}

def overlap(moves,rows):
    ids=code(np.diff(rows.astype(int),axis=1)[:,:N-1])
    seen=np.zeros(len(ids),bool)
    for j in range(18-N):
        seen |= np.isin(ids,code(moves[...,j:j+N-1]))
    return seen

def check_inputs(moves, arm):
    a,b,pairs=check()
    assert moves.shape==(STEPS,16,16)
    hits=overlap(moves,np.vstack((a,b)))
    if arm=='C':
        assert not hits.any()
    z=paths(moves).reshape(STEPS,BATCH,17)
    return z,hits

@torch.inference_mode()
def evaluate(arch,seed,weight):
    net=parent.build(arch,seed)
    net.load_state_dict(torch.load(weight,map_location='cpu',weights_only=True))
    net.cuda().eval().requires_grad_(False)
    a,b,p=check()
    seen=np.vstack((a,b))
    x=torch.tensor(seen[:,:N],dtype=torch.long,device='cuda')
    for j in range(6):
        y=torch.cat([net(row)[:,-1].argmax(1) for row in x.split(512)])
        x=torch.cat((x,y[:,None]),1)
    v=x[:,N:].cpu().numpy().astype('uint8')
    return v

def score(v):
    a,b,p=check()
    seen=np.vstack((a,b))
    ok=v==seen[:,N:]
    one=ok[:,0]
    chain=ok.all(1)
    i,j=p.T
    twins=one[i]&one[len(a)+j]
    per=lambda z: 50*(z[:len(a)].mean()+z[len(a):].mean())
    return [int(one[:len(a)].sum()),int(one[len(a):].sum()),round(per(one),6),
            int(twins.sum()),round(per(chain),6)]

def run():
    parser=argparse.ArgumentParser()
    parser.add_argument('--radius',type=int,default=3,choices=[2,3,4,5])
    parser.add_argument('--arm',choices=['B','C'],default='C')
    parser.add_argument('--passes',type=int,choices=[1,3],default=1)
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    r,arm=args.radius,args.arm
    label=f'r{r}_{arm}'+('' if args.passes==1 else '_x3')
    print('pools',[len(pool(k,r)) for k in [4,5]],flush=True)
    if args.check:
        from streams import corpus
        for seed in SEEDS:
            original=build(seed,2)
            baseline=corpus(seed)
            for c in 'BC':
                assert np.array_equal(paths(original[c]).reshape(STEPS,BATCH,17),baseline[c])
            data,hits=check_inputs(build(seed,r)[arm],arm)
            print(seed,'hits',hits.sum(),data[0,0,:N],data[0,0,N],flush=True)
        return
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    loc=OUT/label
    loc.mkdir(exist_ok=False,parents=True)
    assert parent.STEPS==4000
    total=STEPS*args.passes
    rates=torch.tensor([.001*t/100 if t<=100 else .00055+.00045*math.cos(math.pi*(t-100)/(total-100))
                        for t in range(1,total+1)],device='cuda')
    print(torch.cuda.get_device_name(),torch.__version__,flush=True)
    tests=[torch.as_tensor(testset(k,split),device='cuda').long() for split in ('train','held') for k in (4,5)]
    start=time.perf_counter()
    worker=torch.cuda.Stream()
    worker.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(worker), patch.object(parent,'OUT',loc), patch.object(parent,'STEPS',total), (loc/'learning.csv').open('x',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('arch seed arm step lr mean_train_nll train4 ntrain4 train5 ntrain5 held4 nheld4 held5 nheld5 init corpus'.split())
        # Fixed terminal evaluation, same non-updating monitors as the original trainer.
        for seed in SEEDS:
            data,hits=check_inputs(build(seed,r)[arm],arm)
            if args.passes>1:
                data=np.tile(data,(args.passes,1,1))
            assert len(data)==total
            for arch in ARCHS:
                parent.fit(arch,seed,arm,data,tests,rates,w)
                f.flush()
                v=evaluate(arch,seed,loc/f'{arch}_{seed}_{arm}.pt')
                np.save(loc/f'{arch}_{seed}.npy',v)
                print('FINAL',label,arch,seed,*score(v),round(time.perf_counter()-start,1),flush=True)

if __name__=='__main__':
    run()

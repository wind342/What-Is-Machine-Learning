"""Final-site supervision with shared prefix trees, independent fits per condition."""
import time,csv,hashlib
from model import *


def fit(key,data,sequence,rates):
    arch,seed,ctx,mode=key
    name=f'{arch}_{seed}_{ctx}_{mode}'
    plan=Plan(mode,'cuda')
    model=make(arch,seed)
    init=digest(model)
    net=model.cuda()
    inputs=masked(data[:,:N],ctx)
    targets=data[:,N]
    idx=sequence[0].clone()
    lr=rates[0].clone()
    opt=torch.optim.Adam(net.parameters(),lr=lr,betas=(.9,.98),weight_decay=0.,
                         fused=True,capturable=True)
    total=torch.zeros((),device='cuda')
    def step():
        opt.zero_grad(set_to_none=True)
        ce=plan.loss(net,inputs[idx],targets[idx])
        ce.backward()
        opt.step()
        total.add_(ce.detach())
    g=torch.cuda.CUDAGraph()
    hist=[]
    last=0
    for t in range(1,STEPS+1):
        idx.copy_(sequence[t-1])
        lr.copy_(rates[t-1])
        if t<=5:
            step()
        else:
            if t==6:
                with torch.cuda.graph(g):
                    step()
            g.replay()
        if t in (256,768,1536,2304,3072):
            assert {v['step'].item() for v in opt.state.values()}=={t}
            loss=float(total)/(t-last)
            assert math.isfinite(loss)
            total.zero_()
            last=t
            hist.append([*key,t,float(lr),loss,init])
    net.eval()
    with torch.no_grad():
        pred=torch.cat([greedy(net,a,mode)[0] for a in inputs.split(512)])
        ok=int((pred==targets).sum())
    tmp=OUT/(name+'.tmp')
    torch.save(net.state_dict(),tmp)
    with (OUT/(name+'.csv')).open('w',newline='') as f:
        csv.writer(f,lineterminator='\n').writerows(hist)
    tmp.rename(OUT/(name+'.pt'))
    return ok,loss


def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    print(torch.__version__,torch.cuda.get_device_name(),flush=True)
    OUT.mkdir(exist_ok=True,parents=True)
    data=torch.as_tensor(np.vstack(pools()[:2])[:,:N+1],device='cuda').long()
    assert data.shape==(10296,12)
    print('full, short, target',data[0,:N].tolist(),masked(data[:1,:N],'short')[0].tolist(),data[0,N].item(),flush=True)
    rates=torch.tensor([.001*t/96 if t<=96 else .00055+.00045*math.cos(math.pi*(t-96)/(STEPS-96))
                        for t in range(1,STEPS+1)],device='cuda')
    worker=torch.cuda.Stream()
    worker.wait_stream(torch.cuda.current_stream())
    start=time.perf_counter()
    with torch.cuda.stream(worker):
        for seed in SEEDS:
            sequence=torch.tensor(order(seed),device='cuda')
            for ctx in ('full','short'):
                for mode in MODES:
                    for arch in ARCHS:
                        key=(arch,seed,ctx,mode)
                        if (OUT/f'{arch}_{seed}_{ctx}_{mode}.pt').exists():
                            continue
                        ok,loss=fit(key,data,sequence,rates)
                        print(*key,ok,round(loss,5),round(time.perf_counter()-start,1),flush=True)
    with (HERE/'learning.csv').open('x',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('arch seed context mode step lr mean_loss initial'.split())
        for csvfile in sorted(OUT.glob('*.csv')):
            with csvfile.open() as inp:
                w.writerows(csv.reader(inp))


if __name__=='__main__':
    main()

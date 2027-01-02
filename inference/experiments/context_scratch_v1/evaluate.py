"""Frozen, native discrete decoding. No marginal mixtures during evaluation."""
import time
import hashlib
from model import *

B=1024


def decode(m,x,mode):
    p,t=zip(*(greedy(m,u,mode) for u in x.split(B)))
    draft=torch.cat(t)
    idx=torch.zeros(len(x),device=x.device,dtype=torch.long)
    if mode.startswith('free'):
        for col in draft.unbind(1):
            idx=idx*2+col-ZERO
    return torch.cat(p),idx


def impose(m,x,t):
    a=torch.cat((x,t),1)
    return torch.cat([m(u)[:,-1,:K].argmax(1) for u in a.split(B)])


def asbyte(t):
    return t.cpu().numpy().astype('uint8')


@torch.inference_mode()
def score(key,walks):
    arch,seed,ctx,mode=key
    name=f'{arch}_{seed}_{ctx}_{mode}'
    m=make(arch,seed)
    m.load_state_dict(torch.load(OUT/(name+'.pt'),map_location='cpu',weights_only=True))
    m.cuda().eval().requires_grad_(False)
    before=digest(m)
    free=mode.startswith('free')
    book=codes(length(mode),'cuda') if free else None
    save={}
    for i,data in enumerate(walks):
        x=masked(data[:,:N],ctx)
        y,token=decode(m,x,mode)
        save[f'p{i}']=asbyte(y)
        if free:
            save[f'w{i}']=asbyte(token)
            if i<4:
                allanswers=torch.stack([impose(m,x,t.expand(len(x),-1)) for t in book],1)
                assert torch.equal(allanswers.gather(1,token[:,None]).flatten(),y)
                save[f'f{i}']=asbyte(allanswers)
            if i==1:
                # Equal period weight. Maximize the exact integer numerator.
                h0=(save['f0']==asbyte(walks[0][:,N,None])).sum(0)
                h1=(save['f1']==asbyte(data[:,N,None])).sum(0)
                const=int(np.argmax(h0*len(data)+h1*len(walks[0])))
            if i>=2:
                if i==4:
                    save['const4']=asbyte(impose(m,x,book[const].expand(len(data),-1)))
                save[f'hide{i}']=asbyte(impose(m,masked(x,'short'),book[token]))
        if i>=2:
            # Only exact chains can still pass. Each survivor gets the generated
            # answer appended and a new draft at the next position.
            tail=torch.cat([data[:,:N],y[:,None]],1)
            length_ok=(y==data[:,N]).long()
            for j in range(1,6):
                ids=(length_ok==j).nonzero().flatten()
                if len(ids)==0:
                    break
                next_y,_=decode(m,masked(tail[ids,-N:],ctx),mode)
                length_ok[ids]+=(next_y==data[ids,N+j]).long()
                newcol=y.new_zeros((len(y),1))
                newcol[ids,0]=next_y
                tail=torch.cat([tail,newcol],dim=1)
            save[f'chain{i}']=asbyte(length_ok)
    assert before==digest(m)
    save['state']=np.array(before)
    with (OUT/(name+'.eval')).open('xb') as f:
        np.savez_compressed(f,**save)
    acc=np.mean([(save[f'p{i}']==asbyte(walks[i][:,N])).mean() for i in (2,3)])
    return round(100*acc,2)


def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    data=[torch.as_tensor(a,device='cuda').long() for a in pools()]
    start=time.perf_counter()
    for seed in SEEDS:
        for ctx in ('full','short'):
            for mode in MODES:
                for arch in ARCHS:
                    k=arch,seed,ctx,mode
                    file=OUT/f'{arch}_{seed}_{ctx}_{mode}.pt'
                    if file.with_suffix('.eval').exists():
                        continue
                    if not file.exists():
                        return
                    acc=score(k,data)
                    print(*k,acc,round(time.perf_counter()-start,1),flush=True)


if __name__=='__main__':
    main()

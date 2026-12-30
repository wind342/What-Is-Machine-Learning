"""Witnesses for representability, independent of all training runs."""
from census import *
from torch.func import functional_call, vmap

@torch.no_grad()
def main():
    torch.set_num_threads(2)
    tokens=np.column_stack([(sign.X[:,:4].astype(int)+1)//2,np.full(16,2)])
    x=torch.tensor(tokens,device='cuda')
    # The same separator buffers as the training starts. Only the first three
    # cells are active at length five. Keep the tied embedding and logits.
    words=torch.tensor(weights(16),device='cuda',dtype=torch.float32)
    records=[]
    for seed in range(101,117):
        net=TiedSubwordMultiscalePH(vocab_size=3,width=96,levels=12,seed=seed)
        rng=torch.Generator().manual_seed(seed+500)
        for c in net.cells[:2]:
            c.h.weight.copy_(torch.randn((96,96),generator=rng)/96**.5)
        net.cuda()
        z=[]
        hook=net.cells[2].h.register_forward_pre_hook(lambda _,args:z.append(args[0][:,-1]))
        logits=net(x)[:,-1]
        hook.remove()
        base=(logits[:,1]-logits[:,0]).double()
        U=z[0].double()
        w=(net.embedding.weight[1]-net.embedding.weight[0]).double()
        sv=torch.linalg.svdvals(U)
        assert torch.linalg.matrix_rank(U).item()==16
        right=torch.linalg.pinv(U)
        def real_forward(H):
            return functional_call(net,{'cells.2.h.weight':H},(x,))[:,-1,:2]
        worst=[]
        for t in words.split(1024):
            coef=(t.double()-base)@right.T
            H=(w[None,:,None]*coef[:,None,:]/w.square().sum()).float()
            score=vmap(real_forward)(H)
            gap=(score[:,:,1]-score[:,:,0])*t
            worst.append(gap.min())
        minimum=torch.stack(worst).min().item()
        assert minimum>0
        records.append(dict(seed=seed,rank=16,smallest_sv=sv[-1].item(),
                            worst_margin=minimum,complete_tables=len(words)))
    table('capacity.csv',records)
    print('seeds',len(records),'lowest signed margin',min(z['worst_margin'] for z in records))
if __name__=='__main__':main()

"""Frozen continuation. Save raw top-1 predictions for independent replay."""
import csv
import hashlib
import numpy as np
import torch
from streams import check, testset, ARCHS, ARMS, SEEDS, corpus, N, K
from train import build, OUT, HERE, digest


def sets():
    a,b,ij=check()
    return {'train4':testset(4,'train'),'train5':testset(5,'train'),
            'held4':a,'held5':b,'new6':testset(6,'transfer')},ij


@torch.inference_mode()
def predict(net,rows):
    x=torch.as_tensor(rows,device='cuda',dtype=torch.long)
    def forward(inputs):
        return torch.cat([net(z) for z in inputs.split(512)]).argmax(-1)
    full=forward(x[:,:-1])
    prefix=x[:,:N].clone()
    # Greedy rollout never receives the next six observed symbols.
    for t in range(N,17):
        nxt=forward(prefix)[:,-1:]
        prefix=torch.cat([prefix,nxt],dim=1)
    return full.cpu().numpy().astype('uint8'),prefix[:,N:].cpu().numpy().astype('uint8')


def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    data,tw=sets()
    with (HERE/'learning.csv').open() as f:
        log=list(csv.DictReader(f))
    assert len(log)==18*7
    raw={}
    for seed in SEEDS:
        streams=corpus(seed)
        for arch in ARCHS:
            for arm in ARMS:
                name=f'{arch}_{seed}_{arm}'
                rows=[r for r in log if r['arch']==arch and int(r['seed'])==seed and r['arm']==arm]
                assert [int(r['step']) for r in rows]==[0,100,400,1000,2000,3000,4000]
                net=build(arch,seed)
                assert {r['init'] for r in rows}=={digest(net)}
                assert {r['corpus'] for r in rows}=={hashlib.sha256(streams[arm].tobytes()).hexdigest()}
                net.load_state_dict(torch.load(OUT/(name+'.pt'),map_location='cpu',weights_only=True))
                net.cuda().eval().requires_grad_(False)
                before=digest(net)
                for split,x in data.items():
                    full,free=predict(net,x)
                    # Test frozen outputs also with the suffix physically absent.
                    mismatch=int((full[:,N-1]!=free[:,0]).sum())
                    if mismatch:
                        print(name,split,'full vs prefix rounding differences',mismatch)
                    if split in rows[-1]:
                        assert int(rows[-1][split])==int((full[:,N-1]==x[:,N]).sum())
                    raw[name+'_'+split]=np.column_stack([full,free])
                assert before==digest(net)
                del net
                print('frozen',name,flush=True)
    with (HERE/'decisions.npz').open('xb') as f:
        np.savez_compressed(f,**raw)


if __name__=='__main__':
    main()

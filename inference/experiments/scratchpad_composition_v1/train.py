"""All permutations. Shared checkpoint, four supervised next-token decisions."""
import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from experiments.grokking_relational_overlap_v1.model import GrokTransformer
from experiments.ode1_reach2_v1.reach2 import TiedSubwordMultiscalePH

OUT = ROOT / 'output' / HERE.name
D, S, B = 4, 5, 6
PERMS = list(itertools.permutations(range(4)))
QUESTIONS = list(itertools.product(PERMS, PERMS, range(4)))
SEEDS = (101, 102, 103)
ARCHS = ('reach2', 'transformer')
EPOCHS = (0, 1, 2, 4, 8, 16, 32, 64, 128)
N = len(QUESTIONS)


def setup():
    assert torch.cuda.is_available()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cudnn.allow_tf32 = False


def data(device='cuda'):
    x = torch.tensor([f + g + (q,) for f,g,q in QUESTIONS], device=device)
    z = torch.tensor([f[q] for f,g,q in QUESTIONS], device=device)
    y = torch.tensor([g[f[q]] for f,g,q in QUESTIONS], device=device)
    assert x.shape == (2304,9) and torch.all(torch.bincount(4*z+y)==144)
    return x,z,y


def append(x, *suffix):
    tail = [x.new_full((len(x),1), t) if isinstance(t,int) else t[:,None] for t in suffix]
    return torch.cat([x]+tail,dim=1)


def pack(x,z,y):
    # Causal padding after D is never a prediction target. S predicts z before seeing it.
    rows = torch.stack([append(x,D,B),append(x,S,z),append(x,S,B)],1)
    return rows, torch.stack([y,z,y,y],1)


def logits(net, rows):
    h = net(rows.flatten(0,1)).view(len(rows),3,11,7)
    return torch.stack([h[:,0,9],h[:,1,9],h[:,1,10],h[:,2,10]],1)


def model(arch,seed):
    torch.manual_seed(seed)
    if arch=='reach2':
        m = TiedSubwordMultiscalePH(vocab_size=7,width=160,levels=12,seed=seed)
    else:
        assert arch=='transformer'
        m = GrokTransformer(vocab_size=7, max_context_len=11)
    return m.cuda()


@torch.no_grad()
def evaluate(net,x,z,y):
    net.eval()
    direct = net(append(x,D))[:,-1]
    draft = net(append(x,S))[:,-1]
    written = draft.argmax(-1)
    scratch = net(append(x,S,written))[:,-1].argmax(-1)
    blank = net(append(x,S,B))[:,-1]
    supplied = net(append(x,S,z))[:,-1]
    h = torch.stack([direct,draft,supplied,blank],1)
    target = torch.stack([y,z,y,y],1)
    losses = F.cross_entropy(h.flatten(0,1),target.flatten(),reduction='none').view(N,4).mean(0)
    assert torch.isfinite(losses).all()
    hit = (h.argmax(-1)==target)
    result = dict(zip(('D','Z','H','P'),hit.sum(0).tolist()))
    result.update(C=int((scratch==y).sum()), trace=int(((scratch==y)&hit[:,1]).sum()),
                  loss=losses.tolist())
    net.train()
    return result


def train(out,arch,seed):
    dst = out/f'{arch}_{seed}'
    dst.mkdir()
    m = model(arch,seed)
    x,z,y = data()
    rows,targets = pack(x,z,y)
    rng = np.random.default_rng(seed)
    opt = torch.optim.Adam(m.parameters(),lr=.001,betas=(.9,.98),weight_decay=0.,fused=True)
    torch.cuda.synchronize()
    elapsed = 0.
    for ep in range(129):
        if ep:
            tic = time.perf_counter()
            batches = torch.as_tensor(rng.permutation(N),device='cuda').view(18,128)
            for j,idx in enumerate(batches.unbind()):
                step = (ep-1)*18+j+1
                if step<=32:
                    opt.param_groups[0]['lr'] = .001*step/32
                opt.zero_grad(set_to_none=True)
                pred = logits(m,rows.index_select(0,idx))
                loss = F.cross_entropy(pred.flatten(0,1),targets.index_select(0,idx).flatten())
                loss.backward()
                opt.step()
            torch.cuda.synchronize()
            elapsed += time.perf_counter()-tic
        if ep in EPOCHS:
            r = evaluate(m,x,z,y)
            torch.save(m.state_dict(),dst/f'{ep}.pt')
            active = sum(p.numel() for name,p in m.named_parameters()
                         if not (name.startswith('cells.') and int(name.split('.')[1])>=4))
            r.update(arch=arch,seed=seed,epoch=ep,updates=ep*18,train_sec=elapsed,
                     params=sum(p.numel() for p in m.parameters()),active=active)
            with (dst/'training.jsonl').open('a',encoding='utf8') as f:
                print(json.dumps(r),file=f)
            print(arch,seed,ep,'D P C trace Z H',*(r[k] for k in ['D','P','C','trace','Z','H']),
                  f'{elapsed:.2f}s',flush=True)


def preflight():
    x,z,y = data()
    rows,t = pack(x,z,y)
    i = QUESTIONS.index(((2,0,3,1),(1,3,0,2),1))
    assert t[i].tolist()==[1,0,1,1]
    assert torch.equal(t[:,0], x[:,4:8].gather(1,x[:,:4].gather(1,x[:,8:])).flatten())
    print(rows[i].tolist(),t[i].tolist())
    for arch in ARCHS:
        m=model(arch,101).eval()
        with torch.no_grad():
            a = x[:128]
            ref = torch.stack([m(p)[:,-1] for p in
                               (append(a,D),append(a,S),append(a,S,z[:128]),append(a,S,B))],1)
            obs = logits(m,rows[:128])
            torch.testing.assert_close(ref,obs,rtol=1e-4,atol=2e-5)
            if arch=='reach2':
                seen=[]
                hooks=[cell.register_forward_hook(lambda mod,args,out,k=k: seen.append(k))
                       for k,cell in enumerate(m.cells)]
                for length in (9,10,11):
                    seen.clear()
                    m(rows[:128,0,:length])
                    assert seen==[0,1,2,3]
                for hook in hooks:
                    hook.remove()
            print(arch,'max causal packing delta',float((ref-obs).abs().max()))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--preflight',action='store_true')
    parser.add_argument('--out',type=Path,default=OUT)
    args=parser.parse_args()
    setup()
    print(torch.__version__,torch.cuda.get_device_name(),flush=True)
    if args.preflight:
        preflight()
    else:
        args.out.mkdir(parents=True,exist_ok=False)
        (args.out/'device.json').write_text(json.dumps(dict(torch=torch.__version__,
            gpu=torch.cuda.get_device_name(),numpy=np.__version__,precision='float32')))
        for seed in SEEDS:
            for arch in ARCHS:
                train(args.out,arch,seed)

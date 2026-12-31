"""Fit the full endpoint table with the Paper 25 backbones, Adam and one common data order."""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent/'output'/'training'
sys.path.insert(0,str(ROOT/'evidence'))
from experiments.grokking_relational_overlap_v1.model import GrokTransformer
from experiments.ode1_reach2_v1.reach2 import TiedSubwordMultiscalePH

SEED = 101
BATCH = 256
EPOCHS = 64


class Bits:
    name = 'bits'
    vocab = 3
    context = 32

    def rows(self,x,y):
        return torch.cat([x, x.new_full((len(x),1),2), y],1)

    def objective(self,model,rows):
        logits = model(rows[:,:-1])[:,16:].float()
        return F.cross_entropy(logits.flatten(0,1),rows[:,17:].flatten())

    def predict(self,model,x):
        prefix = torch.cat([x,x.new_full((len(x),1),2)],1)
        for _ in range(16):
            token = model(prefix)[:,-1].argmax(-1,keepdim=True)
            prefix = torch.cat([prefix,token],1)
        return prefix[:,17:]


def build(arch,interface):
    torch.manual_seed(SEED)
    if arch=='reach2':
        return TiedSubwordMultiscalePH(vocab_size=interface.vocab,width=160,levels=12,seed=SEED)
    assert arch=='transformer'
    return GrokTransformer(vocab_size=interface.vocab,max_context_len=interface.context)


@torch.inference_mode()
def measure(model,interface,x,y):
    model.eval()
    pred = torch.cat([interface.predict(model,v) for v in x.split(1024)])
    model.train()
    assert pred.shape==y.shape
    return pred.cpu().numpy().astype('u1'), int((pred!=y).sum()), int((pred!=y).any(1).sum())


def run(arch,interface,epochs=EPOCHS,lr=.001):
    out = OUT/interface.name/arch
    out.mkdir(parents=True,exist_ok=False)
    with np.load(OUT/'endpoints.npz') as d:
        assert set(d.files)=={'x','y'} and d['x'].shape==d['y'].shape==(65536,16)
        x,y = (torch.tensor(d[k],device='cuda',dtype=torch.long) for k in ('x','y'))
    model = build(arch,interface).cuda()
    rate = torch.tensor(lr/32,device='cuda')
    opt = torch.optim.Adam(model.parameters(),lr=rate,betas=(.9,.98),capturable=True,fused=True)
    rng = np.random.default_rng(SEED)
    rows = interface.rows(x,y)
    batch = rows[:BATCH].clone()
    per = len(rows)//BATCH
    assert BATCH*per==len(rows)
    def update():
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
            val = interface.objective(model,batch)
        val.backward()
        opt.step()
        return val.detach()

    graph = torch.cuda.CUDAGraph()
    t0 = time.perf_counter()
    history = []
    print(arch,interface.name,torch.cuda.get_device_name(),torch.__version__,flush=True)
    for e in range(1,epochs+1):
        order = torch.tensor(rng.permutation(len(rows)),device='cuda')
        shuffled = rows[order].view(per,BATCH,-1)
        total = torch.zeros((),device='cuda')
        for j in range(per):
            step = (e-1)*per+j+1
            end = max(0.,(step/(epochs*per)-.72)/.28)
            rate.fill_(lr*min(1.,step/32)*(.52+.48*math.cos(math.pi*end)))
            batch.copy_(shuffled[j])
            if step<=10:
                loss = update()
            else:
                if step==11:
                    with torch.cuda.graph(graph,stream=torch.cuda.current_stream()):
                        loss = update()
                graph.replay()
            total.add_(loss)
        rec = dict(epoch=e,step=step,loss=total.item()/per,lr=rate.item())
        if e in (1,4,8,16,32,48,epochs) or e%8==0 and rec['loss']<.002:
            assert all(s['step'].item()==step for s in opt.state.values())
            pred,errors,bad = measure(model,interface,x,y)
            rec.update(errors=errors,wrong_rows=bad)
            torch.save(model.state_dict(),out/f'epoch{e}.pt')
            np.save(out/f'epoch{e}.npy',pred)
        rec['seconds']=round(time.perf_counter()-t0,2)
        history.append(rec)
        if 'errors' in rec or e%4==0:
            print(arch,rec,flush=True)
        (out/'history.json').write_text(json.dumps(history,indent=2))
        assert math.isfinite(rec['loss'])
        if rec.get('errors')==0:
            break
    print('Active',sum(p.numel() for p in opt.state),flush=True)


def both(interface):
    torch.set_num_threads(2)
    with torch.cuda.stream(torch.cuda.Stream()):
        for arch in ('reach2','transformer'):
            run(arch,interface)


if __name__=='__main__':
    base = OUT
    for arm in ("A","B"):
        OUT = base/arm
        both(Bits())

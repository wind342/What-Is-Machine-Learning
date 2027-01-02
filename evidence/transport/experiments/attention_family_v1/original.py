"""Constructive existence test. Use the untouched Paper 25 forward methods."""
import csv
import math
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'indirect_composition_v2'))
import sweep as s


def scale(norm, squared):
    return math.sqrt(squared / 80 + norm.eps)


def uniform_read(block, src, dst, squared, offset=0):
    # Keep Q and K zero. The original 4 heads all give weight 1/17.
    m = block.self_attn
    n = len(src)
    m.in_proj_weight[160:160+n].copy_(17*scale(block.norm1, squared)*src)
    m.in_proj_bias[160:160+n].fill_(offset)
    m.out_proj.weight[:, :n].copy_(dst.T)


def gate(block, index, vector, threshold, scale_in, output, slope):
    block.linear1.weight[index].copy_(slope*scale_in*vector)
    block.linear1.bias[index] = -slope*threshold
    block.linear2.weight[:, index].copy_(output/10)


@torch.no_grad()
def build(reverse, fixed):
    model = s.build('position' if fixed else 'transformer').double().eval()
    for p in model.parameters():
        p.zero_()
    for m in model.modules():
        if isinstance(m, nn.LayerNorm):
            m.weight.fill_(1)
    # Rows are orthonormal contrasts perpendicular to the LayerNorm mean.
    i = torch.arange(1, 74, dtype=torch.double)[:, None]
    j = torch.arange(80, dtype=torch.double)[None, :]
    basis = torch.cos(math.pi*i*(j+0.5)/80)/math.sqrt(40)
    assert (basis @ basis.T - torch.eye(73)).abs().max() < 1e-12
    assert basis.sum(1).abs().max() < 1e-12
    pos,tok,q,addr,payload,out = basis.split((17,8,8,8,24,8))
    model.pos[0].copy_(pos)
    model.token.weight.copy_(tok)
    first,second = model.blocks
    # Each symbol occurs twice in the two permutations, plus one query.
    uniform_read(first, tok, q, 2, -2)
    # Store an address on the selected first-table row. Store each
    # second-table value in a dedicated three-coordinate position.
    bits = torch.tensor([[2*((v>>b)&1)-1 for b in range(3)] for v in range(8)],
                        dtype=torch.double)/math.sqrt(3)
    bank = torch.einsum('vb,ibd->ivd', bits, payload.view(8,3,80))
    a,b = (8,0) if reverse else (0,8)
    gain = scale(first.norm2,3)
    for k in range(8):
        for v in range(8):
            slot = 8*k+v
            gate(first,slot,pos[a+k]+q[k]+tok[v],2.5,gain,addr[v],20)
            gate(first,64+slot,pos[b+k]+tok[v],1.5,gain,bank[k,v],20)
    # Only marked rows carry a nonzero value. Each has squared norm 4.
    fields = torch.cat([addr,payload])
    uniform_read(second,fields,fields,4)
    gain = scale(second.norm2,12)  # query row plus 1 address and 8 values
    for k in range(8):
        for v in range(8):
            gate(second,8*k+v,addr[k]+bank[k,v],5/3,gain,out[v],30)
    model.read[1].weight.copy_(out)
    for block in model.blocks:
        m = block.self_attn
        assert not m.in_proj_weight[:160].count_nonzero() and not m.in_proj_bias[:160].count_nonzero()
    return model


@torch.inference_mode()
def main():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.mha.set_fastpath_enabled(False)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(torch.__version__,device,torch.cuda.get_device_name() if device=='cuda' else '')
    with np.load(s.task.OUT/'inputs.npz') as saved:
        arrays = {k:saved[k] for k in saved.files}
    assert set(arrays)=={'train_agree','train_conflict','test_agree','test_conflict'}
    for k,x in arrays.items():
        assert x.shape == (s.N if k.startswith('train') else s.TEST,17)
        assert ((x>=0)&(x<8)).all()
        assert (np.sort(x[:,:16].reshape(-1,8))==np.arange(8)).all()
    rows = []
    for reverse in (False,True):
        models = [build(reverse,f) for f in (False,True)]
        assert all(torch.equal(a,b) for a,b in zip(*[m.parameters() for m in models]))
        for fixed,model in enumerate(models):
            model.to(device=device,dtype=torch.float32)
            for name,x in arrays.items():
                inputs = torch.as_tensor(x,dtype=torch.long,device=device)
                # Only the independent scoring function sees the correct answer.
                y = torch.as_tensor(s.task.answers(x)[int(reverse)],device=device)
                logits = torch.cat([model(batch) for batch in inputs.split(1024)])
                other = logits.clone()
                other.scatter_(1,y[:,None],-torch.inf)
                margin = logits.gather(1,y[:,None]).flatten()-other.amax(1)
                row = dict(order='reverse' if reverse else 'forward',
                           model='position' if fixed else 'dynamic',split=name,
                           correct=int((margin>0).sum()),total=len(x),
                           min_margin=float(margin.min()),parameters=sum(p.numel() for p in model.parameters()))
                print(row,flush=True)
                assert row['correct']==len(x)
                rows.append(row)
    with (HERE/'original.csv').open('x',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


if __name__=='__main__':
    main()

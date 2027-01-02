"""Repeat the frozen 3,209 site validation intervention for all three models."""
from collections import defaultdict
import math
import numpy as np
import torch
from torch.nn import functional as F
from model import ARCH, SEEDS, DEPTH, R, load
from audit import restore, write


def sites(v):
    rows = []
    for start in range(0,len(v)-1,512):
        window = v[start:start+512]
        loc, matches = defaultdict(list), defaultdict(list)
        for t in range(len(window)):
            loc[window[t]].append(t)
            if t < 2:
                continue
            key = tuple(window[t-2:t+1])
            earlier = matches[key]
            earlier.append(t)
            if len(earlier) != 2:
                continue
            j = earlier[0]+1
            if t-j < 16:
                continue
            old = window[j]
            nearby = [k for k in loc[old] if k>=3 and t-k>=16 and
                      4<=abs(k-j)<=(t-j)*.25 and window[k-1]!=window[j-1]]
            if not nearby or window[t-8] == old:
                continue
            k = min(nearby, key=lambda p:abs(p-j))
            offset = start % 4096
            rows.append((start-offset,t+offset,j+offset,k+offset,old,window[t-8]))
    rows = np.array(rows)
    assert len(rows)==3209 and (rows[:,1]<4096).all()
    return rows[np.argsort(rows[:,1])]


@torch.inference_mode()
def interventions(net, v, rows):
    stream = torch.tensor(v, device="cuda")
    outputs = []
    for r in np.array_split(rows, math.ceil(len(rows)/4)):
        length = (max(r[:,1])//512+1)*512
        b = len(r)
        start,t,j,k,old,new = torch.tensor(r.T,device="cuda")
        i = torch.arange(b,device="cuda")
        cols = torch.arange(length,device="cuda")[None,:]
        index = torch.where(cols<=t[:,None], start[:,None]+cols, 0)
        x = stream[index].masked_fill(cols>t[:,None],0).repeat(3,1)
        assert torch.equal(x[i,j],old) and torch.equal(x[i,k],old)
        x[i+b,j] = new
        x[i+2*b,k] = new
        assert torch.equal(x[b:2*b].sort(-1).values,x[2*b:].sort(-1).values)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            z = net(x)[torch.arange(3*b,device="cuda"),t.repeat(3)].float().view(3,b,-1)
        pred = z.argmax(-1)
        truth = stream[start+t+1]
        outputs.append(torch.stack([z[:,i,old]-z[:,i,new],(pred==old).float(),
                                    (pred==new).float(),(pred==truth).float(),
                                    z.log_softmax(-1)[:,i,truth]],dim=-1).cpu().numpy())
    y = np.concatenate(outputs,axis=1)
    for mode, scores in zip(("natural","matched","control"),y,strict=True):
        margin,old,new,acc,logp = scores.astype(np.float64).mean(0)
        yield dict(edit=mode,n=len(rows),correct=int(scores[:,3].sum()),accuracy=acc,
                   old_choice=old,new_choice=new,margin=margin,logp=logp)


@torch.inference_mode()
def inspect_read(net,v,rows):
    # Read the unedited selector's probabilities at the two historical sites.
    stream = torch.tensor(v, device="cuda")
    points = []
    for start in np.unique(rows[:,0]):
        sub = rows[rows[:,0]==start]
        _,t,j,k,_,_ = torch.tensor(sub.T,device="cuda")
        x = net.embedding(stream[start:start+4096][None,:])
        with torch.autocast("cuda",dtype=torch.bfloat16):
            for i in range(DEPTH):
                lag = 1 << i
                src = F.pad(x[:,:-lag],(0,0,lag,0))
                y = net.cells[i](x,src)
                x = torch.where(torch.arange(x.shape[1],device=x.device)[None,:,None]>=lag,y,x)
            query,key,_ = net.read(x)[0].chunk(3,-1)
        scores = (query[t].float() @ key.float().T) / math.sqrt(R)
        scores.masked_fill_(torch.arange(len(key),device=x.device)[None,:]>=t[:,None],-torch.inf)
        probs = scores.softmax(-1)
        ii = torch.arange(len(sub),device=x.device)
        points.append(torch.stack([probs[ii,j],probs[ii,k],1./t,probs.amax(-1),
                                   (probs[ii,j]>probs[ii,k]).float()],1))
    all_points = torch.cat(points).double()
    assert len(all_points) == len(rows)
    return dict(zip(("matched","control","uniform","largest","matched_above_control"),
                    all_points.mean(0).tolist(), strict=True))


if __name__=="__main__":
    seq,_,_ = load()
    v = seq["validation"].astype(np.int64)
    rows = sites(v)
    edits, reads = [], []
    for seed in SEEDS:
        for a in ARCH:
            model = restore(a,seed)
            if a=="route":
                reads.append(dict(seed=seed,**inspect_read(model,v,rows)))
            for item in interventions(model,v,rows):
                edits.append(dict(seed=seed,arch=a,**item))
            print(seed,a,[r["correct"] for r in edits[-3:]],flush=True)
            del model
    assert len(edits)==27 and len(reads)==3
    write("interventions",edits)
    write("read_weights",reads)

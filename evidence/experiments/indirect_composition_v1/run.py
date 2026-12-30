"""Matched data and update budgets. No model selection on held-out answers."""
import json
import math
import time

import numpy as np
import torch
from torch.nn import functional as F

from task import OUT, N, TEST, BATCH, MODES, MODELS, make, answers, arm
from models import build

EPOCHS = 48
PROBES = (0,4,16,32,EPOCHS)


def gpu(x):
    return torch.as_tensor(x,device="cuda",dtype=torch.long)


def balanced(x):
    u,v = answers(x)
    key = 64*x[:,-1]+8*u+v
    order = np.argsort(key,kind="stable").reshape(448,-1)
    assert np.all(key[order]==key[order[:,:1]])
    return x[order[:,:16].flatten()]


def triple(x):
    return tuple(map(gpu,(x,*answers(x))))


def gradient(net, data, kind):
    x,u,v = data
    params = tuple(net.parameters())
    result = None
    for i in range(0,len(x),BATCH):
        s = slice(i,i+BATCH)
        z = net(x[s])
        if kind=="margin":
            m = (z.gather(1,u[s,None])-z.gather(1,v[s,None])).sum()
        else:
            m = F.cross_entropy(z,(u if kind=="forward" else v)[s],reduction="sum")
        grads = torch.autograd.grad(m/len(x),params,allow_unused=True)
        flat = torch.cat([g.flatten() for g in grads if g is not None])
        if result is None:
            result = flat
        else:
            result.add_(flat)
    return result


def probe(net,T,U):
    # Same frozen parameters for both virtual CE steps. Q = I.
    h = gradient(net,U,"margin")
    b = gradient(net,T,"forward")
    c = gradient(net,T,"reverse")
    db,dc = (-h@b).item(),(-h@c).item()
    return dict(active=h.numel(),d_forward=db,d_reverse=dc,contrast=db-dc,
                alignment=F.cosine_similarity(h,c-b,dim=0).item())


@torch.no_grad()
def predict(net,x):
    return torch.cat([net(b).argmax(1) for b in x.split(2*BATCH)])


def train(arrays,name,mode,log,*,restart=False):
    net = build(name).cuda()
    tag = name+"_"+mode
    if restart:
        net.load_state_dict(torch.load(OUT/(tag+".pt"),map_location="cpu",weights_only=True))
        tag += "_extra"
    opt = torch.optim.Adam(net.parameters(),lr=1e-3,fused=True)
    order = torch.Generator(device="cuda").manual_seed(202)
    x,y = map(gpu,arm(arrays,mode))
    T = triple(balanced(arrays["train_conflict"]))
    U = triple(arrays["test_conflict"])
    A = triple(arrays["test_agree"])
    index = torch.empty(BATCH,dtype=torch.long,device="cuda")
    graph = torch.cuda.CUDAGraph()
    start = time.perf_counter()
    print("Starting",tag,flush=True)

    def backward():
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=torch.bfloat16,cache_enabled=False):
            loss = F.cross_entropy(net(x[index]),y[index])
        loss.backward()
        return loss

    def measure(epoch):
        net.eval()
        p = predict(net,U[0])
        a = predict(net,A[0])
        size = N if epoch==EPOCHS else 8*BATCH
        fit = predict(net,x[:size])
        elapsed = epoch + (EPOCHS if restart else 0)
        row = dict(model=name,mode=mode,epoch=elapsed,steps=elapsed*(N//BATCH),
                   total=sum(w.numel() for w in net.parameters()),
                   fit_n=size,fit=int((fit==y[:size]).sum()),
                   agree=int((a==A[1]).sum()),forward=int((p==U[1]).sum()),
                   reverse=int((p==U[2]).sum()),**probe(net,T,U))
        row["seconds"] = time.perf_counter()-start
        log.write(json.dumps(row,allow_nan=False)+"\n")
        log.flush()
        print(f'{tag} {elapsed:2d} fit {row["fit"]/size:.2%} agree {row["agree"]/TEST:.2%} '
              f'F {row["forward"]/TEST:.2%} R {row["reverse"]/TEST:.2%} '
              f'{row["seconds"]:.1f}s',flush=True)
        if epoch==EPOCHS:
            torch.save(net.state_dict(),OUT/(tag+".pt"))
            np.savez(OUT/(tag+".npz"),conflict=p.cpu().numpy(),agree=a.cpu().numpy())
        net.train()

    measure(0)
    step = 0
    for epoch in range(1,EPOCHS+1):
        opt.param_groups[0]["lr"] = 0.0001+0.00045*(1+math.cos(math.pi*(epoch-1)/(EPOCHS-1)))
        if restart:
            opt.param_groups[0]["lr"] *= 0.3
        for ids in torch.randperm(N,device="cuda",generator=order).split(BATCH):
            index.copy_(ids)
            if step<4:
                loss = backward()
            else:
                if step==4:
                    with torch.cuda.graph(graph):
                        loss = backward()
                graph.replay()
            opt.step()
            step += 1
        if not torch.isfinite(loss).item():
            raise FloatingPointError((tag,epoch))
        if epoch in PROBES:
            measure(epoch)
    assert step==EPOCHS*N//BATCH


def main():
    torch.backends.mha.set_fastpath_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    arrays = make()
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/"events.jsonl").open("x",encoding="utf8") as log:
        print(torch.__version__,torch.cuda.get_device_name(),flush=True)
        np.savez_compressed(OUT/"inputs.npz",**arrays)
        with torch.cuda.stream(torch.cuda.Stream()):
            for name in MODELS:
                for mode in MODES:
                    train(arrays,name,mode,log)


if __name__=="__main__":
    main()

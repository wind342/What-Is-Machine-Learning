"""Final-state replay, frozen read interventions, cached decoding and validation slices."""
import csv
import math
import numpy as np
import torch
from torch.nn import functional as F
from model import ARCH, HERE, SEEDS, SHA, Reach3, baseline, build, load, path, records, ref, tag
from run import evaluate
from cache import measure


def write(file, rows):
    with (HERE / (file + ".csv")).open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def restore(a, seed):
    net = Reach3(seed) if a == "route" else build(a, seed)
    state = torch.load(path(a,seed), weights_only=True, map_location="cpu")
    assert state["step"] == 18970
    net.load_state_dict(state["net"], strict=True)
    return net.cuda().eval()


def groups(val):
    # Longest suffix ending in the target that occurred strictly earlier in
    # the same context, capped at four. Never provided to the model.
    lengths = np.zeros(len(val)-1, dtype=np.int64)
    for start in range(0, len(lengths), ref.L):
        tokens = val[start:start+ref.L+1].tolist()
        seen = set()
        for i in range(len(tokens)-1):
            for k in range(1, min(i+1, 4)+1):
                seen.add(tuple(tokens[i+1-k:i+1]))
            for k in range(1, min(i+1, 4)+1):
                if tuple(tokens[i+2-k:i+2]) in seen:
                    lengths[start+i] = k
    return lengths


@torch.inference_mode()
def pieces(net, val, sizes, groups, expected):
    raw = torch.tensor(val.astype(np.int64),device="cuda")
    loss = []
    for t in range(0,len(val)-1,ref.N):
        a = raw[t:t+ref.N+1]
        y = a[1:]
        x = F.pad(a[:-1], (0,ref.N-len(y))).view(ref.B,ref.L)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            logits = net(x).flatten(0,1)[:len(y)]
            loss.append(F.cross_entropy(logits,y,reduction="none"))
    bits = torch.cat(loss).cpu().numpy().astype(np.float64)/math.log(2)
    weights = sizes[val[1:]].astype(np.int64)
    assert abs(bits.sum()/weights.sum()-expected) < 1e-5
    out = []
    for k in range(5):
        mask = groups == k
        out.append(dict(suffix=k, targets=int(mask.sum()), bytes=int(weights[mask].sum()),
                        bits=bits[mask].sum(), bpb=bits[mask].sum()/weights[mask].sum()))
    return out


@torch.inference_mode()
def main():
    seq,lens,cfg = load()
    sizes = torch.tensor(lens.astype(np.int64),device="cuda")
    batch, order, n = ref.windows(seq["train"])
    assert np.array_equal(np.sort(order.cpu().numpy()), np.arange(len(order)))
    assert np.array_equal(batch[:,1:].reshape(-1)[:n].cpu().numpy(),seq["train"][1:])
    assert torch.equal(order[-2:], torch.arange(len(order)-2,len(order),device="cuda"))
    del batch
    ids = torch.tensor(seq["test"][:ref.L].astype(np.int64),device="cuda")[None]
    masks = groups(seq["validation"])
    assert np.bincount(masks).tolist() == [84592, 136253, 51086, 22068, 31248]
    results, curves, sliced, controls = [], [], [], []
    for seed in SEEDS:
        old = baseline(seed,order,n)
        for a in ARCH:
            net = restore(a,seed)
            logs = records(a,seed)
            assert logs[-1]["complete"]
            assert all(logs[0][k]==old[k] for k in ("total","seed","order_sha","targets"))
            item, = [r for r in logs if r.get("name")==tag(a)]
            assert item["seen"] == n and item["step"] == old["total"]
            if a=="route":
                x = ids.repeat(2,1)
                x[1,2048:] = x[0,:2048]
                z = net(x)
                torch.testing.assert_close(z[0,:2048], z[1,:2048], rtol=0, atol=0)
                del z
            step = 0
            for r in logs:
                if "updates" in r:
                    assert r["step"]==min(old["total"],step+(128 if step else 32))
                    step = r["step"]
                    assert r["tokens"]==min(n,step*ref.N)
                    train = r["updates"][tag(a)]["loss"]
                if "validation" in r and r.get("name",tag(a))==tag(a):
                    vr = r["validation"] if "name" in r else r["validation"][tag(a)]
                    curves.append(dict(seed=seed,arch=a,step=step,tokens=min(n,step*ref.N),
                                       last_block_train_nats=train,bpb=vr["bpb"],top1=vr["top1"]))
            assert step == old["total"]
            for split in ("validation","test"):
                s = evaluate(net,seq[split],sizes)
                assert s["n"]==len(seq[split])-1
                assert s["bytes"]==cfg["splits"][split]["source_bytes"]-int(lens[seq[split][0]])
                for k,x in s.items():
                    assert math.isclose(x,item[split][k],rel_tol=1e-6,abs_tol=1e-8)
            measured = measure(net,ids)
            row = dict(seed=seed, arch=a, parameters=sum(p.numel() for p in net.parameters()),
                       val_bpb=item["validation"]["bpb"],test_bpb=s["bpb"],ppl=s["ppl"],
                       top1=s["top1"],tokens_s=item["tokens_s"],train_sec=item["sec"],
                       incremental_peak_bytes=item["extra_peak"],**measured,
                       weights_sha=SHA(path(a,seed).read_bytes()).hexdigest())
            results.append(row)
            print(seed,a,row["test_bpb"],measured,flush=True)
            for mode in (("learned","uniform","off") if a=="route" else ("original",)):
                if a=="route":
                    net.mode = mode
                    vr = evaluate(net,seq["validation"],sizes)
                    controls.append(dict(seed=seed,mode=mode,bpb=vr["bpb"],top1=vr["top1"]))
                else:
                    vr = item["validation"]
                for g in pieces(net,seq["validation"],lens,masks,vr["bpb"]):
                    sliced.append(dict(seed=seed,arch=a,mode=mode,**g))
            del net
    assert [len(rs) for rs in (results,curves,sliced,controls)]==[9,72,75,9]
    for filename,rs in zip(("endpoints","validation","suffix","controls"),
                           (results,curves,sliced,controls),strict=True):
        write(filename,rs)


if __name__=="__main__":
    main()

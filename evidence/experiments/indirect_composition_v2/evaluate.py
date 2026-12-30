"""Replay checkpoints and separate selection of a rule from fitting the common rows."""
import csv
from sweep import *


def log_rows(name,level,order):
    mode=mode_at(level,order)
    folder=source(name,level)
    file=folder/("events.jsonl" if folder==task.OUT else f"{name}_{mode}.jsonl")
    rows=[json.loads(line) for line in file.read_text().splitlines()]
    found=[r for r in rows if r["model"]==name and r["mode"]==mode]
    assert tuple(r["epoch"] for r in found)==ref.PROBES
    assert all(r["steps"]==r["epoch"]*128 for r in found)
    return found


def rate(hits,mask):
    return float(hits[mask].mean()) if mask.any() else None


def write_csv(name,rows):
    with (OUT/name).open("w",newline="",encoding="utf8") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def verify_tables(arrays):
    banks=[]
    for split in ("train","test"):
        a,b=[arrays[split+"_"+kind] for kind in ("agree","conflict")]
        pairs=np.concatenate([a[:,:16],b[:,:16]]).reshape(-1,2,8)
        assert np.all(np.sort(pairs,axis=-1)==np.arange(8))
        # Each table maps to a unique base-eight numeric code.
        codes=pairs@(8**np.arange(8))
        assert np.unique(np.sort(codes,axis=1),axis=0).shape[0]==len(codes)
        banks.append(np.unique(codes))
    assert not np.intersect1d(*banks).size
    return list(map(len,banks))


def replay(name,level,mode,tx,ty,marked,u,a,test_f,test_r,test_a,metrics):
    folder=source(name,level)
    tag=f"{name}_{mode}"
    net=build(name)
    state=torch.load(folder/(tag+".pt"),map_location="cpu",weights_only=True)
    net.load_state_dict(state)
    net.cuda().eval()
    p=ref.predict(net,u).cpu().numpy()
    q=ref.predict(net,a).cpu().numpy()
    with np.load(folder/(tag+".npz")) as saved:
        assert np.array_equal(p,saved["conflict"])
        assert np.array_equal(q,saved["agree"])
    assert ((p==test_f).sum(),(p==test_r).sum(),(q==test_a).sum())==(
        metrics["forward"],metrics["reverse"],metrics["agree"])
    fit=ref.predict(net,tx).cpu().numpy()==ty
    assert metrics["fit_n"]==N and fit.sum()==metrics["fit"]
    return dict(fit=float(fit.mean()),fit_marked=rate(fit,marked),
                fit_unmarked=rate(fit,~marked),agreement=float((q==test_a).mean())),p


def main():
    torch.backends.mha.set_fastpath_enabled(False)
    torch.backends.cuda.matmul.allow_tf32=False
    arrays=pool()
    banks=verify_tables(arrays)
    u,a=[arrays["test_"+k] for k in ("conflict","agree")]
    test_f,test_r=task.answers(u)
    test_a,test_b=task.answers(a)
    assert (test_a==test_b).all() and (test_f!=test_r).all() and len(a)==len(u)==TEST
    u,a=ref.gpu(u),ref.gpu(a)
    rows=[]
    curves=[]
    cells=[]
    for level,x in levels(arrays):
        f,r=task.answers(x)
        marked=f!=r
        tx=ref.gpu(x)
        for name in NAMES:
            pair=[]
            for order in (ORDERS if level else ("agree",)):
                mode=mode_at(level,order)
                logs=log_rows(name,level,order)
                last=logs[-1]
                info,p=replay(name,level,mode,tx,r if order=="reverse" else f,marked,
                              u,a,test_f,test_r,test_a,last)
                cells.append(dict(model=name,level=level,mode=mode,
                                  source="prior" if source(name,level)==task.OUT else "new",
                                  count=int(marked.sum()),**info,active=last["active"],total=last["total"],
                                  f_hits=int(last["forward"]),r_hits=int(last["reverse"]),
                                  seconds=last["seconds"]))
                for t in logs:
                    curves.append(dict(level=level,**t))
                pair.append((p,info))
            (pf,bf),(pr,br)=pair[0],pair[-1]
            i,j=pf==test_f,pr==test_r
            rows.append(dict(level=level,fraction=level/64,informative=int(marked.sum()),model=name,
                             forward=float(i.mean()),reverse=float(j.mean()),
                             both=int((i&j).sum()),paired=float((i&j).mean()),
                             mean=float((i.mean()+j.mean())/2),
                             agree=(bf["agreement"]+br["agreement"])/2))
            print(level,name,"both",rows[-1]["both"],"forward",round(i.mean(),4),
                  "reverse",round(j.mean(),4),flush=True)
    assert len(cells)==36 and len(curves)==180 and len(rows)==20
    write_csv("trajectories.csv",curves)
    write_csv("fit.csv",cells)
    write_csv("paired.csv",rows)
    (OUT/"verified.json").write_text(json.dumps(dict(table_banks=banks,checkpoints=len(cells),
        train_predictions=len(cells)*N,held_predictions=len(cells)*TEST*2),indent=2))


if __name__=="__main__":
    main()

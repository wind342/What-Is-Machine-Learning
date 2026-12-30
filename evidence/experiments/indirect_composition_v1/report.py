"""Reproduce all final predictions, tabulate the paired outcomes and local probes."""
import json
import numpy as np
import torch
from task import OUT, N, TEST, MODES, MODELS, answers, arm
from models import build
from run import EPOCHS, PROBES, gpu, predict


def audit(data):
    keys = {}
    for k,x in data.items():
        n = N if k.startswith("train") else TEST
        assert x.shape == (n,17)
        for col in (0,8):
            assert np.all(np.sort(x[:,col:col+8],axis=1)==np.arange(8))
        q = x[:,16]
        i = np.arange(n)
        u,v = x[i,8+x[i,q]],x[i,x[i,8+q]]
        assert np.array_equal([u,v],answers(x))
        counts = np.bincount(64*q+8*u+v,minlength=512).reshape(8,8,8)
        agree = k.endswith("agree")
        assert np.array_equal(counts,np.broadcast_to(
            (np.eye(8,dtype=bool)==agree)*(n//(64 if agree else 448)),counts.shape))
        keys[k] = np.unique(x[:,:16].reshape(-1,8),axis=0)
    train = {tuple(r) for k in keys if k.startswith("train") for r in keys[k]}
    test = {tuple(r) for k in keys if k.startswith("test") for r in keys[k]}
    assert train.isdisjoint(test)
    return len(train),len(test)


def evaluate(data,rows):
    torch.backends.mha.set_fastpath_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    a = data["test_agree"]
    x = data["test_conflict"]
    f,r = answers(x)
    pairs = {}
    for name in MODELS:
        final = {}
        for mode in MODES:
            row = rows[name,mode,EPOCHS]
            assert row["fit_n"]==N and row["steps"]==6144
            tag = name+"_"+mode
            net = build(name)
            net.load_state_dict(torch.load(OUT/(tag+".pt"),map_location="cpu",weights_only=True))
            net.cuda().eval()
            with np.load(OUT/(tag+".npz")) as archive:
                p = predict(net,gpu(x)).cpu().numpy()
                pa = predict(net,gpu(a)).cpu().numpy()
                assert np.array_equal(p,archive["conflict"])
                assert np.array_equal(pa,archive["agree"])
            assert row["forward"]==(p==f).sum() and row["reverse"]==(p==r).sum()
            assert row["agree"]==(pa==answers(a)[0]).sum()
            tx,ty = arm(data,mode)
            assert row["fit"]==(predict(net,gpu(tx)).cpu().numpy()==ty).sum()
            final[mode]=p
        pairs[name] = int(((final["forward"]==f)&(final["reverse"]==r)).sum())
    return pairs


def main():
    rows = {}
    for line in (OUT/"events.jsonl").read_text().splitlines():
        d = json.loads(line)
        key = d["model"],d["mode"],d["epoch"]
        assert key not in rows
        rows[key]=d
    assert len(rows)==len(MODES)*len(MODELS)*len(PROBES)
    with np.load(OUT/"inputs.npz") as archive:
        data = dict(archive)
    nt,nu = audit(data)
    pairs = evaluate(data,rows)
    lines = [
        "# Learning the order of two permutations",
        "",
        "Each input lists f(0)…f(7), g(0)…g(7), then q. The two possible targets "
        "are F = g(f(q)) and R = f(g(q)). A trains on F = R. B and C train on the "
        "same F ≠ R rows with targets F and R respectively. Only the final label is supervised.",
        "",
        "## How often did both versions answer the same new question correctly?",
        "",
        "| Model | Active parameters | Stored parameters | B correct AND C correct | Rate |",
        "|---|---:|---:|---:|---:|"]
    for name in MODELS:
        t = rows[name,"forward",EPOCHS]
        lines.append(f'| {name} | {t["active"]:,} | {t["total"]:,} | '
                     f'{pairs[name]:,} / {TEST:,} | {pairs[name]/TEST:.2%} |')
    lines += ["","## Final top-1 predictions",
              "",
              "On agreement questions the two answers coincide. On conflict questions "
              "the last three columns partition all predictions. For A both orders fit the "
              "training labels equally well. A uniform guess selects either particular answer 12.5% of the time.",
              "",
              "| Model | Training | Train accuracy | New agreement | New conflict F | New conflict R | Other | Run (s) |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for name in MODELS:
        for mode in MODES:
            t = rows[name,mode,EPOCHS]
            lines.append(f'| {name} | {mode} | {t["fit"]/N:.2%} | {t["agree"]/TEST:.2%} | '
                         f'{t["forward"]/TEST:.2%} | {t["reverse"]/TEST:.2%} | '
                         f'{1-(t["forward"]+t["reverse"])/TEST:.2%} | {t["seconds"]:.1f} |')
    lines += ["","## Learning speed on the conflict set","",
              "Checkpoints were fixed before training. Each column reports accuracy under the trained order.",
              "",
              "| Model | Order | "+" | ".join(f"Epoch {e}" for e in PROBES)+" |",
              "|---|---|"+"---:|"*len(PROBES)]
    for name in MODELS:
        for mode in ("forward","reverse"):
            rates = [rows[name,mode,e][mode]/TEST for e in PROBES]
            lines.append(f"| {name} | {mode} | "+" | ".join(f"{r:.2%}" for r in rates)+" |")
    if (OUT/"extra.jsonl").exists():
        extra = [json.loads(line) for line in (OUT/"extra.jsonl").read_text().splitlines()]
        t = extra[-1]
        assert t["epoch"]==2*EPOCHS and t["fit_n"]==N
        for field in ("forward","reverse","agree"):
            assert extra[0][field]==rows["reach","forward",EPOCHS][field]
        net = build("reach")
        net.load_state_dict(torch.load(OUT/"reach_forward_extra.pt",map_location="cpu",weights_only=True))
        net.cuda().eval()
        tx,ty = arm(data,"forward")
        assert t["fit"]==(predict(net,gpu(tx)).cpu().numpy()==ty).sum()
        with np.load(OUT/"reach_forward_extra.npz") as archive:
            for split in ("conflict","agree"):
                inp = data["test_"+split]
                p = predict(net,gpu(inp)).cpu().numpy()
                assert np.array_equal(p,archive[split])
                assert (p==answers(inp)[0]).sum()==t["forward" if split=="conflict" else "agree"]
        lines += ["","## Separate Reach2 fit check","",
                  "Forward training accuracy lagged at epoch 48. Starting from that checkpoint, "
                  "we restarted Adam and the shuffle sequence with the same data for 48 extra epochs "
                  "at a learning rate decaying from 0.0003 to 0.00003. This follow-up has double "
                  "the update budget and is excluded from the tables above.",
                  "",
                  f'At epoch 96, {t["fit"]:,}/{N:,} training rows ({t["fit"]/N:.2%}) and '
                  f'{t["forward"]:,}/{TEST:,} conflict rows ({t["forward"]/TEST:.2%}) were correct.']
    lines += ["","## Design and replay","",
              f"Data seed 401. The train and test sets use {nt:,} and {nu:,} distinct permutations "
              "respectively with zero overlap across either slot. Each training arm uses 114,688 "
              "examples. Each test set contains 8,960 examples. Counts are uniform over valid "
              "(q,F,R) triples within each set. Conflict and agreement are different input populations.",
              "",
              "One initialization per architecture (101), shuffle seed 202. Full batches of 896, "
              "128 updates per epoch, 48 epochs, Adam, no weight decay, cross-entropy, "
              "cosine schedule from 0.001 to 0.0001. BF16 autocast for training and FP32 evaluation. "
              "Times include probes and evaluation. The final weights are used in every cell.",
              "",
              "The MLP uses flattened one-hot symbols and three 230-unit hidden layers. "
              "Original Reach2 reads the last position with tied embeddings, width 96 and no address head. "
              "Only distances 1, 2, 4, 8 and 16 execute for 17 tokens. The two-layer Transformer "
              "uses learned positions, four heads, width 80, feedforward width 264, pre-norm and full attention. "
              "This compares whole models under a common budget. The designs also differ in position "
              "encoding, information flow and readout.",
              "",
              "All nine saved models reproduced all training counts and every prediction on both "
              "test sets after reload. See inputs.npz, events.jsonl and each model's .pt and .npz files.",
              "",
              "## Paper 19 local response","",
              "At frozen weights let h be the parameter gradient of the mean F minus R logit on "
              "8,960 unseen conflict questions. On a fixed 7,168-row balanced subset of the B/C "
              "training inputs let b and c be the respective mean cross-entropy gradients. For A "
              "these are hypothetical new constraints. The two directional rates are −h·b and −h·c. "
              "Their difference h·(c−b) contracts the unseen-to-training Jacobian block with Q = I. "
              "The cosine between h and c−b reports alignment without scale. A strict local flip "
              "requires the first rate positive and the second negative. These virtual infinitesimal "
              "steps omit Adam's memory and preconditioner. They never update the weights.",
              "",
              "| Model | Training | Epoch | F rate | R rate | Difference | Cosine |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for name in MODELS:
        for mode in MODES:
            for epoch in PROBES:
                t = rows[name,mode,epoch]
                lines.append(f'| {name} | {mode} | {epoch} | {t["d_forward"]:.5g} | '
                             f'{t["d_reverse"]:.5g} | {t["contrast"]:.5g} | {t["alignment"]:.4f} |')
    (OUT/"REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    print("\n".join(lines[:24]))


if __name__=="__main__":
    main()

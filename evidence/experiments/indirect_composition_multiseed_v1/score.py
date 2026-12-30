"""Replay every final checkpoint, then pair within initialization before averaging."""
import csv
import json
from statistics import mean, stdev

import numpy as np
import torch

from repeat import OUT, SEEDS, directory, init, modes, original, s, setup


def logs(seed, name, level, mode):
    if seed == 101:
        return original.log_rows(name, level, mode)
    path = directory(seed, name, level) / f"{name}_{mode}.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert tuple(row["epoch"] for row in rows) == s.ref.PROBES
    assert all(row["steps"] == row["epoch"]*128 and row["mode"] == mode
               and row["model"] == name for row in rows)
    return rows


def write_csv(name, rows):
    with (OUT / name).open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def describe(values):
    return dict(mean=mean(values), sd=stdev(values), low=min(values), high=max(values))


@torch.no_grad()
def main():
    arrays, pools, hashes = setup()
    settings = json.loads((OUT / "settings.json").read_text())
    assert settings["init_hashes"] == hashes
    x, xa = arrays["test_conflict"], arrays["test_agree"]
    # Scalar indexing checks the order independently of vectorized training labels.
    f = np.array([r[8 + r[r[16]]] for r in x])
    r = np.array([row[row[8 + row[16]]] for row in x])
    assert np.all(f != r)
    ya, yb = s.task.answers(xa)
    assert np.array_equal(ya, yb)
    u, a = s.ref.gpu(x), s.ref.gpu(xa)
    with (s.OUT / "paired.csv").open() as src:
        ref = {(int(row["level"]), row["model"]): row for row in csv.DictReader(src)}
    paired, checkpoints, summary = [], [], []
    for level, train in pools.items():
        tf, tr = s.task.answers(train)
        tx = s.ref.gpu(train)
        by_name = {}
        for name in s.NAMES:
            by_name[name] = []
            for seed in SEEDS:
                pred, fit, agreement = [], [], []
                for mode in modes(level):
                    path = directory(seed, name, level)
                    tag = f"{name}_{mode}"
                    history = logs(seed, name, level, mode)
                    last = history[-1]
                    assert last["steps"] == 6144 and last["fit_n"] == s.N
                    net = init(name, seed=seed)
                    net.load_state_dict(torch.load(path / (tag+".pt"), map_location="cpu",
                                                   weights_only=True))
                    net.cuda().eval()
                    p = s.ref.predict(net, u).cpu().numpy()
                    q = s.ref.predict(net, a).cpu().numpy()
                    with np.load(path / (tag+".npz")) as saved:
                        np.testing.assert_array_equal(p, saved["conflict"])
                        np.testing.assert_array_equal(q, saved["agree"])
                    correct = int((s.ref.predict(net, tx).cpu().numpy() ==
                                   (tr if mode == "reverse" else tf)).sum())
                    counts = [correct, int((p==f).sum()), int((p==r).sum()), int((q==ya).sum())]
                    assert counts == [last[k] for k in ("fit", "forward", "reverse", "agree")]
                    checkpoints.append(dict(seed=seed, level=level, model=name, mode=mode,
                                            train=correct, f_hits=counts[1], r_hits=counts[2],
                                            agree=counts[3], epoch32=history[-2][mode if mode!="agree" else "agree"]))
                    assert history[-2]["epoch"] == 32
                    pred.append(p)
                    fit.append(correct)
                    agreement.append(counts[3])
                i, j = pred[0] == f, pred[-1] == r
                both = int((i & j).sum())
                assert level or both == 0
                if seed == 101:
                    assert both == int(ref[level, name]["both"])
                row = dict(seed=seed, level=level, informative=level*s.N//64, model=name,
                           both=both, forward=int(i.sum()), reverse=int(j.sum()),
                           train_f=fit[0], train_r=fit[-1], agree_mean=mean(agreement))
                paired.append(row)
                by_name[name].append(row)
            for metric in ("both", "forward", "reverse", "agree_mean", "train_f", "train_r"):
                n = s.N if metric.startswith("train") else s.TEST
                summary.append(dict(level=level, model=name, metric=metric,
                                    **describe([100*t[metric]/n for t in by_name[name]])))
        diffs = [100*(d["both"]-p["both"])/s.TEST
                 for d,p in zip(by_name["transformer"],by_name["position"],strict=True)]
        summary.append(dict(level=level, model="dynamic_minus_position", metric="both",
                            **describe(diffs)))
        print(level, "paired gaps (pp)", diffs, flush=True)
    assert len(paired) == 60 and len(checkpoints) == 108
    write_csv("checkpoints.csv", checkpoints)
    write_csv("paired.csv", paired)
    write_csv("summary.csv", summary)
    print("Replayed", len(checkpoints), "checkpoints", flush=True)


if __name__ == "__main__":
    main()

"""Frozen inference with no target in the decoding path."""
import json
import sys
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "context_scratch_v1"))
import model as cs
import train as stream

K, N = cs.K, cs.N
LENS = (1, 2, 4)


def permute(n):
    order = np.random.default_rng(2700 + n).permutation(n)
    donor = np.empty_like(order)
    donor[order] = np.roll(order, 1)
    assert (donor != np.arange(n)).all()
    return donor


def decode(net, x, bits):
    assert x.shape[1] == N == 11

    def logits(z):
        return torch.cat([net(u)[:, -1] for u in z.split(512)])

    def answer(z):
        return logits(z)[:, :K].argmax(1)

    def join(a, b):
        return torch.cat([a, b], 1)

    p = torch.as_tensor(permute(len(x)), device=x.device)
    first = logits(x)
    d = dict(direct=first[:, :K].argmax(1))
    for kind in (["site", "bit"] if bits else ["site"]):
        seq, z = x, first
        if kind == "bit":
            stop = x.new_full((len(x),), 4)
            optional = x.new_zeros(len(x))
        for j in range(1, 5):
            if kind == "bit":
                nxt = cs.ZERO + z[:, cs.ZERO:].argmax(1)
                end = (stop == 4) & (z[:, :K].amax(1) >= z[:, cs.ZERO:].amax(1))
                stop[end] = j - 1
                optional[end] = z[end, :K].argmax(1)
            else:
                nxt = z[:, :K].argmax(1)
            seq = join(seq, nxt[:, None])
            z = logits(seq)
            if j not in LENS:
                continue
            w = seq[:, N:]
            if kind == "site":
                assert torch.equal(w[:, 0], d["direct"])
            d[f"{kind}_append_{j}"] = z[:, :K].argmax(1)
            d[f"{kind}_swap_{j}"] = answer(join(x, w[p]))
            d[f"{kind}_reread_{j}"] = answer(join(w, x))
            d[f"{kind}_reswap_{j}"] = answer(join(w[p], x))
            if kind == "bit":
                d[f"blank_{j}"] = answer(join(x, torch.full_like(w, cs.BLANK)))
        d[kind + "_writes"] = seq[:, N:]
        if kind == "bit":
            optional[stop == 4] = d["bit_append_4"][stop == 4]
            d["optional"], d["length"] = optional, stop
    return {k: v.cpu().numpy().astype(np.uint8) for k, v in d.items()}


@torch.inference_mode()
def run():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    dest = HERE.parents[1] / "output" / HERE.name
    dest.mkdir(parents=True, exist_ok=True)
    meta = dict(device=torch.cuda.get_device_name(), torch=str(torch.__version__), weights={})
    banks = dict(zip(("held4", "held5", "new6"), cs.pools()[2:]))
    assert [len(z) for z in banks.values()] == [704, 2860, 44220]
    print(meta, "Example", banks["held4"][0, :N], "target", banks["held4"][0, N], flush=True)
    for src, base in [("direct", cs), ("stream", stream)]:
        with np.load(base.HERE / "decisions.npz") as ref:
            for seed in cs.SEEDS:
                for arch in cs.ARCHS:
                    direct = src == "direct"
                    key = f"{arch}_{seed}_" + ("full_direct" if direct else "C")
                    net = (cs.make if direct else stream.build)(arch, seed)
                    net.load_state_dict(torch.load(base.OUT / (key + ".pt"), map_location="cpu", weights_only=True))
                    net.cuda().eval().requires_grad_(False)
                    assert not net.training and not any(p.requires_grad for p in net.parameters())
                    before = cs.digest(net)
                    if direct:
                        assert str(ref[key+"__state"]) == before
                    results = {}
                    for i, (bank, data) in enumerate(banks.items(), 2):
                        x = torch.tensor(data[:, :N], dtype=torch.long, device="cuda")
                        d = decode(net, x, direct)
                        prior = ref[key+f"__p{i}"] if direct else ref[key+"_"+bank][:, 16]
                        assert np.array_equal(d["direct"], prior), (key, bank, (d["direct"] != prior).sum())
                        if not direct:
                            assert np.array_equal(d["site_writes"], ref[key+"_"+bank][:, 16:20])
                        results.update({bank+"__"+k: v for k, v in d.items()})
                    assert before == cs.digest(net)
                    meta["weights"][key] = before
                    with (dest / (key+".npz")).open("xb") as f:
                        np.savez_compressed(f, **results)
                    print(key, "frozen, direct predictions verified", flush=True)
                    del net
    with (dest / "meta.json").open("x") as f:
        json.dump(meta, f, indent=2)


if __name__ == "__main__":
    run()

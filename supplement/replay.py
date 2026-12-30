"""Paper 19 operator on Paper 25. Compute a JVP before each original Adam update."""
from pathlib import Path
import sys
import time
import numpy as np
import torch
from torch.func import functional_call, jvp, vmap

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent / "evidence"
OUT = HERE / "output"
SRC = ROOT / "records/constraint_transfer_v1"
sys.path.insert(0, str(ROOT / "experiments/constraint_transfer_v1"))
from reach import TiedSubwordMultiscalePH, sign, S, STEPS, LR, B, DEV

BLOCK = 16
N = S*BLOCK
KEYS = ("sign_switch", "pfh_switch")


def design():
    with np.load(SRC/"design.npz") as d, np.load(SRC/"subset.npz") as sel:
        for k in KEYS:
            assert np.array_equal(sel[k], np.arange(len(d[k])))
        pairs = np.concatenate([d[k][:, 1:] for k in KEYS])
    assert pairs.shape == (385, 2, 3)
    assert np.array_equal(pairs[:, 0, [0, 2]], pairs[:, 1, [0, 2]])
    assert np.all(sign.COUNT[pairs[:, 0, 1] ^ pairs[:, 1, 1]] == 1)
    assert np.all(pairs[:, 0, 1] > pairs[:, 1, 1])
    m, y, q = pairs.reshape(-1, 3).T
    assert not (q & m).any() and (sign.COUNT[m] == 9).all() and (sign.COUNT[q] == 5).all()
    tokens = np.column_stack(((sign.X[:, :4].astype(int)+1)//2, np.full(16, 2)))
    assert np.array_equal(tokens[:, :4] @ [8, 4, 2, 1], np.arange(16))
    ix = np.nonzero(m[:, None] & B)[1].reshape(-1, 9)
    probe = np.nonzero(q[:, None] & B)[1].reshape(-1, 5)
    return tokens, ix, (y[:, None] >> ix) & 1, probe


def main(observations=False):
    path = OUT / ("observations.npy" if observations else "trace.npz")
    if path.exists():
        raise FileExistsError(f"{path} exists. Use a fresh copy for another replay.")
    if observations and not (OUT / "trace.npz").exists():
        raise FileNotFoundError("Run replay.py without --observations first.")
    torch.set_num_threads(2)
    t0 = time.perf_counter()
    assert torch.cuda.is_available() and (S, STEPS, LR) == (16, 96, .002)
    print(torch.__version__, torch.cuda.get_device_name(), flush=True)
    tokens, ix, labels, probes = design()
    x = torch.tensor(tokens, device=DEV)
    full = x.expand(N, -1, -1)
    train, y, test = [torch.tensor(a, device=DEV) for a in (tokens[ix], labels, tokens[probes])]
    xs, ys, us = [a[:BLOCK].repeat_interleave(S, 0) for a in (train, y, test)]
    models = [TiedSubwordMultiscalePH(vocab_size=3, width=96, levels=12, seed=s)
              for s in range(101, 101+S)]
    model = models[0]

    def stack(kind):
        entries = [dict(getattr(m, kind)()) for m in models]
        return {k: torch.stack([d[k].detach() for d in entries]).to(DEV).repeat(BLOCK, *([1]*v.ndim))
                for k, v in entries[0].items() if not k.startswith("cells.") or int(k.split(".")[1]) < 3}

    init = stack("named_parameters")
    buf = stack("named_buffers")
    p = {k: torch.nn.Parameter(v.clone()) for k, v in init.items()}
    assert sum(v[0].numel() for v in p.values()) == 83235

    def apply(params, buffers, inputs):
        return functional_call(model, (params, buffers), (inputs,))[:, -1, :2]

    forward = vmap(apply)

    def margin(params):
        z = forward(params, buf, us)
        return z[:, :, 1]-z[:, :, 0]

    opt = torch.optim.Adam(p.values(), lr=LR, capturable=True, fused=True)
    b1, b2 = opt.defaults["betas"]
    eps = opt.defaults["eps"]
    correction = torch.tensor([[(1-b1**s), (1-b2**s)**0.5] for s in range(1, STEPS+1)], device=DEV)
    scale = correction[0].clone()

    def gradient():
        opt.zero_grad(set_to_none=True)
        logits = forward(p, buf, xs)
        loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), ys.flatten(), reduction="sum") / 9
        loss.backward()
        if observations:
            return (logits.detach().argmax(-1) == ys).all(-1)

    @torch.no_grad()
    def forecast():
        # Eq. (8): dt = -eta Q_t [beta m + (1-beta) g].
        # Compute Q from the current gradient and pre-update second moment.
        total, fresh = {}, {}
        for name, par in p.items():
            st, g = opt.state[par], par.grad
            v = (b2*st["exp_avg_sq"]).addcmul_(g, g, value=1-b2)
            factor = (-LR/scale[0]) / (v.sqrt_().div_(scale[1]).add_(eps))
            total[name] = torch.lerp(st["exp_avg"], g, 1-b1)*factor
            fresh[name] = ((1-b1)*g)*factor
        z, dz = jvp(margin, (p,), (total,))
        _, dg = jvp(margin, (p,), (fresh,))
        return torch.stack((z, dz, dg))

    def step():
        fits = gradient()
        result = fits if observations else forecast()
        opt.step()
        return result

    for _ in range(3):
        gradient()
        opt.step()
    step()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        snapshot = step()
    trace = torch.empty((STEPS, *snapshot.shape), device=DEV, dtype=snapshot.dtype)
    paths, ends, tables = [], [], []
    for i in range(0, len(train), BLOCK):
        count = min(BLOCK, len(train)-i)
        size = count*S
        with torch.no_grad():
            for dst, src in zip((xs, ys, us), (train, y, test)):
                dst[:size].copy_(src[i:i+count].repeat_interleave(S, 0))
            for key, par in p.items():
                par.copy_(init[key])
                for v in opt.state[par].values():
                    v.zero_()
        for j in range(STEPS):
            scale.copy_(correction[j])
            graph.replay()
            trace[j].copy_(snapshot)
        with torch.no_grad():
            assert opt.state[p["output_bias"]]["step"].item() == STEPS
            if observations:
                last = (forward(p, buf, xs).argmax(-1) == ys).all(-1)
                paths.append(torch.cat([trace, last[None]])[:, :size].cpu().numpy())
            else:
                paths.append(trace[:, :, :size].cpu().numpy())
            ends.append(margin(p)[:size].cpu().numpy())
            tables.append((forward(p, buf, full)[:size].argmax(-1).cpu().numpy() @ B).astype('u2'))
        if i % (BLOCK*8)==0:
            print(i+count, '/', len(train), 'arms', round(time.perf_counter()-t0,1), 's', flush=True)
    tables = np.concatenate(tables).reshape(-1,2,S)
    if observations:
        with np.load(OUT/"trace.npz") as tr:
            assert np.array_equal(tables, tr["tables"])
            assert np.array_equal(np.concatenate(ends).reshape(-1,2,S,5),tr["margin"][...,-1])
        obs = np.concatenate(paths, axis=1).T.reshape(-1,2,S,STEPS+1)
        with (OUT/"observations.npy").open('xb') as f:
            np.save(f,obs)
        print('Matched replay. Training fits recorded:',obs.shape)
        return
    trace = np.concatenate(paths, axis=2).reshape(STEPS,3,-1,2,S,5)
    start, pred, fresh = [np.moveaxis(trace[:,k], 0, -1) for k in range(3)]
    end = np.concatenate(ends).reshape(-1,2,S,5,1)
    state = np.concatenate([start, end], -1)
    assert all(np.isfinite(a).all() for a in (state, pred, fresh))
    assert np.array_equal(state[:, 0, :, :, 0], state[:, 1, :, :, 0])
    assert np.allclose(pred[...,0],fresh[...,0],atol=2e-6)
    with np.load(SRC/"reach.npz") as old:
        ref = np.concatenate([old[k][:,1:] for k in KEYS])
    print('Full tables reproduced:', (tables==ref).sum(), '/', tables.size, flush=True)
    OUT.mkdir(exist_ok=True)
    with (OUT/"trace.npz").open('xb') as f:
        np.savez(f, margin=state, predicted=pred, fresh=fresh, tables=tables, queries=probes[::2])
    print('Total seconds',round(time.perf_counter()-t0,1))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--observations', action='store_true')
    args = parser.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        main(args.observations)

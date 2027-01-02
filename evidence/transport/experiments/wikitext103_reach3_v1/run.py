"""Train new routes from scratch, reusing the matched uncapped update and stream."""
import json
import math
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import torch
from model import Reach3, RawArm, SEEDS, load, ref, baseline, build, folder, path


class RouteArm(ref.Arm):
    update = RawArm.update

    def __init__(self, seed):
        with patch.object(ref, "build", lambda arch, s: Reach3(s)):
            super().__init__("route", "projected", seed)


def evaluate(net, data, sizes):
    def ppl(x):
        return math.exp(x) if x < math.log(sys.float_info.max) else None
    with patch.object(ref, "math", SimpleNamespace(exp=ppl, log=math.log)):
        return ref.evaluate(net, data, sizes)


@torch.no_grad()
def check(arm, seed, first):
    net = arm.model
    old = build("reach", seed).cuda()
    assert arm.params == 741376 and len(net.cells) == 12
    assert all(torch.equal(net.state_dict()[k], x) for k,x in old.state_dict().items())
    x = first[:-1].long().repeat(2,1)
    x[1,2048:] = first[:2048]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        torch.testing.assert_close(net(x), old(x), rtol=0, atol=0)
    # Exercise nonzero routing on a separate test copy without changing the run.
    import copy
    probe = copy.deepcopy(net)
    probe.write.weight.copy_(probe.read.weight[:32].T)
    z = probe(x[:, :64].clone())
    xx = x[:, :64].clone()
    xx[1, 32:] = x[0, 128:160]
    changed = probe(xx)
    torch.testing.assert_close(changed[:, :32], z[:, :32], rtol=0, atol=0)
    h = probe.embedding(xx)
    q,k,v = probe.read(h).chunk(3,-1)
    weights = (q[:,1:] @ k[:,:-1].transpose(1,2)) / math.sqrt(q.size(2))
    weights.masked_fill_(torch.ones_like(weights, dtype=torch.bool).triu(1), -torch.inf)
    expected = h[:,1:] + probe.write(weights.softmax(-1) @ v[:,:-1])
    torch.testing.assert_close(probe.select(h)[:,1:], expected, atol=1e-6, rtol=1e-5)
    assert torch.equal(probe.select(h)[:,0],h[:,0])
    print("First inputs / targets",first[:8].tolist(),first[1:9].tolist(), flush=True)


def run(seed):
    assert seed in SEEDS and (ref.L,ref.B,ref.STEP) == (4096,2,128)
    seq, sizes, cfg = load()
    assert json.loads((ref.OUT/"verified.json").read_text())["manifest"] == cfg
    batch, order, n = ref.windows(seq["train"])
    prior = baseline(seed,order,n)
    sizes = torch.tensor(sizes.astype(np.int64),device="cuda")
    count = prior["total"]
    arm = RouteArm(seed)
    check(arm,seed,batch[order[0]])
    folder("route",seed).mkdir(parents=True,exist_ok=False)
    log = folder("route",seed)/"log.jsonl"
    ref.emit(log,device=torch.cuda.get_device_name(),torch_version=str(torch.__version__),
             seed=seed, total=count, targets=n, order_sha=prior["order_sha"], params=arm.params)
    start = time.perf_counter()
    turn = 0
    while arm.i < count:
        end = min(count,arm.i+(ref.STEP if turn else 32))
        stats = arm.block(batch,order,n,end)
        stats["above_one"] = stats.pop("clip")
        turn += 1
        ref.emit(log,step=end,tokens=min(n,end*ref.N),wall=round(time.perf_counter()-start,2),
                 updates={arm.name: stats})
        if turn == 1 or turn % 24 == 0:
            ref.emit(log,step=end,validation={arm.name:evaluate(arm.model,seq["validation"],sizes)})
    assert all(int(st["step"]) == count for st in arm.opt.state.values())
    with path("route",seed).open("xb") as f:
        torch.save(dict(net=arm.model.state_dict(),step=count),f)
    ref.emit(log,name=arm.name,step=count,seen=n,sec=arm.seconds,tokens_s=n/arm.seconds,
             extra_peak=arm.peak,validation=evaluate(arm.model,seq["validation"],sizes),
             test=evaluate(arm.model,seq["test"],sizes))
    ref.emit(log,complete=True,elapsed=time.perf_counter()-start)


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        run(int(sys.argv[1]))

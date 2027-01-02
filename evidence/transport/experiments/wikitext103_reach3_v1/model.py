"""One learned, strictly past content read inside the original twelve PFH calls."""
import csv
import json
from pathlib import Path
import sys
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "output" / HERE.name
PRIOR = HERE.parent / "wikitext103_unclipped_v1"
sys.path.insert(0, str(PRIOR))
from unclipped import RawArm, SEEDS, SHA, build, load, location, ref
from reach2 import TiedSubwordMultiscalePH

DEPTH = 3
R = 32
ARCH = ("reach", "route", "transformer")


class Reach3(TiedSubwordMultiscalePH):
    def __init__(self, seed):
        torch.manual_seed(seed)
        super().__init__(width=96, levels=12, vocab_size=4096, seed=seed)
        self.read = nn.Linear(96, 3 * R, bias=False)
        self.write = nn.Linear(R, 96, bias=False)
        nn.init.zeros_(self.write.weight)
        self.mode = "learned"

    def select(self, state, cache=None):
        if self.mode == "off" or state.size(1) < 2:
            return state
        q, k, v = self.read(state).unsqueeze(1).chunk(3, -1)
        if cache is not None:
            n = state.size(1)
            cache[0, :, :, :n].copy_(k)
            cache[1, :, :, :n].copy_(v)
        if self.mode == "uniform":
            q = torch.zeros_like(q)
        else:
            assert self.mode == "learned"
        # Row t-1 of this call sees keys 0..t-1, and supplies state t.
        z = F.scaled_dot_product_attention(q[:, :, 1:], k[:, :, :-1], v[:, :, :-1],
                                           is_causal=True)
        return state + F.pad(self.write(z.squeeze(1)), (0, 0, 1, 0))

    def forward(self, tokens):
        x = self.embedding(tokens)
        n = x.size(1)
        for i, cell in enumerate(self.cells):
            lag = 1 << i
            if lag < n:
                source = F.pad(x[:, :-lag], (0, 0, lag, 0))
                updated = cell(x, source)
                valid = torch.arange(n, device=x.device) >= lag
                x = torch.where(valid[None, :, None], updated, x)
            if i+1 == DEPTH:
                x = self.select(x)
        return F.linear(x, self.embedding.weight, self.output_bias)


def folder(a, s):
    return OUT / str(s) if a == "route" else location(s)


def tag(a):
    return a + "_projected"


def records(a, s):
    return [json.loads(line) for line in (folder(a,s) / "log.jsonl").read_text().splitlines()]


def path(a, s):
    return folder(a,s) / (tag(a) + ".pt")


def baseline(s, order, n):
    log = records("reach", s)
    assert log[0]["seed"] == s and log[-1]["complete"]
    assert log[0]["total"] == len(order)//ref.B == 18970
    assert log[0]["targets"] == n == 155397533
    assert log[0]["order_sha"] == SHA(order.cpu().numpy()).hexdigest()
    with (PRIOR / "endpoints.csv").open() as f:
        hashes = {r["arch"]: r["raw_weights_sha"] for r in csv.DictReader(f)
                  if r["optimizer"] == "projected" and int(r["seed"]) == s}
    for a in ("reach", "transformer"):
        assert SHA(path(a,s).read_bytes()).hexdigest() == hashes[a]
    return log[0]

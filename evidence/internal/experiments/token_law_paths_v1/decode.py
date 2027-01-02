"""Recover Paper 25 greedy strings from internal differentials. No endpoint labels."""
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / 'output' / HERE.name
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE.parent / 'next_token_law_v1'))
from run import build
from experiments.rule30_paths_v1.path import Path as Integral

CASES = [(arch, rule, seed) for arch in ('reach2', 'transformer')
         for rule in 'BA' for seed in (101, 202, 303)]
torch.backends.cuda.matmul.allow_tf32 = False


def source(arch, rule, seed):
    folder = ('next_token_law_reach2_v1/expanded' if arch == 'reach2'
              else 'next_token_law_v1_expanded')
    return ROOT / 'output' / folder / f'{rule}_{seed}.pt'


def name(case):
    return '_'.join(map(str, case))


def frozen(case):
    arch, _, seed = case
    m = build(seed, arch)
    m.load_state_dict(torch.load(source(*case), map_location='cpu', weights_only=True))
    return m.eval().requires_grad_(False).cuda()


def prompts(case):
    with np.load(source(*case).parent / 'language.npz') as d:
        return d['x'].astype(np.int64), d['train']


@torch.inference_mode()
def extract(case, nodes):
    x, train = prompts(case)
    path = Integral(frozen(case), nodes)
    inputs = torch.from_numpy(x).cuda()
    batch = 1024 if not nodes else 8192 // nodes
    scores = torch.cat([path.decode(b) for b in inputs.split(batch)])
    assert scores.isfinite().all()
    pred = scores.argmax(-1).byte().cpu().numpy()
    if not nodes:
        np.save(OUT / name(case), pred)
    # Check *after* the entire autoregressive pass, never repair a prefix.
    native = np.load(source(*case).with_suffix('.npy'))
    diff = pred != native
    return dict(case=name(case), nodes=nodes, mismatched_tokens=int(diff.sum()),
                mismatched_prompts=int(diff.any(1).sum()),
                mismatched_held=int(diff[~train].any(1).sum()),
                sha256=hashlib.sha256(source(*case).read_bytes()).hexdigest())


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True, parents=True)
    start = time.monotonic()
    for c in CASES:
        row = extract(c, 0)
        (OUT / (name(c)+'.json')).write_text(json.dumps(row))
        print(round(time.monotonic()-start, 1), row, flush=True)

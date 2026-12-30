"""Replicate the two-table sweep, varying initialization only."""
from functools import partial
from pathlib import Path
import hashlib
import json
import sys
import time

import torch

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "output" / HERE.name
sys.path.insert(0, str(HERE.parent / "indirect_composition_v2"))
import sweep as s
import evaluate as original

SEEDS = (101, 102, 103)
RUN_ORDER = ("transformer", "position", "mlp", "reach")


def init(name, *, seed):
    if name == "position":
        torch.manual_seed(seed)
        return s.Position()
    return s.models.build(name, seed=seed)


def setup():
    torch.backends.mha.set_fastpath_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    arrays = s.pool()
    s.prepare(arrays)
    assert original.verify_tables(arrays) == [36224, 4096]
    pools = dict(s.levels(arrays))
    for seed in SEEDS:
        dynamic = init("transformer", seed=seed)
        fixed = init("position", seed=seed)
        assert all(torch.equal(a, fixed.state_dict()[k]) for k, a in dynamic.state_dict().items())
    digests = {}
    for name in RUN_ORDER:
        digests[name] = []
        for seed in SEEDS:
            state = init(name, seed=seed).state_dict()
            digest = hashlib.sha256()
            for key, tensor in state.items():
                digest.update(key.encode())
                digest.update(tensor.numpy().tobytes())
            digests[name].append(digest.hexdigest())
            if seed == 101:
                assert all(torch.equal(state[k], v) for k, v in s.build(name).state_dict().items())
        assert len(set(digests[name])) == len(SEEDS)
    assert digests["transformer"] == digests["position"]
    return arrays, pools, digests


def directory(seed, name, level):
    if seed == 101:
        return s.source(name, level)
    return OUT / str(seed) / f"d{level:02}"


def modes(level):
    return s.ORDERS if level else ("agree",)


def main():
    arrays, pools, digests = setup()
    spec = dict(seeds=list(SEEDS), init_hashes=digests, shuffle=202,
                epochs=s.ref.EPOCHS, batch=s.task.BATCH,
                train_hashes={str(l): hashlib.sha256(x.tobytes()).hexdigest()
                              for l, x in pools.items()},
                device=torch.cuda.get_device_name(), torch=torch.__version__)
    OUT.mkdir(parents=True, exist_ok=True)
    settings = OUT / "settings.json"
    if settings.exists():
        assert json.loads(settings.read_text()) == spec
    else:
        settings.write_text(json.dumps(spec, indent=2)+"\n")
    for l in s.LEVELS:
        for name in RUN_ORDER:
            for mode in modes(l):
                assert (directory(101, name, l) / f"{name}_{mode}.pt").is_file()
                assert original.log_rows(name, l, mode)[-1]["steps"] == 6144
    s.ref.arm = s.train_view
    start = time.perf_counter()
    count = 0
    with torch.cuda.stream(torch.cuda.Stream()):
        for level in (1, 16, 4, 64, 0):
            arrays["mix"] = pools[level]
            for seed in SEEDS[1:]:
                s.ref.build = partial(init, seed=seed)
                for name in RUN_ORDER:
                    folder = directory(seed, name, level)
                    folder.mkdir(parents=True, exist_ok=True)
                    s.ref.OUT = folder
                    for mode in modes(level):
                        tag = name + "_" + mode
                        log = folder / (tag + ".jsonl")
                        count += 1
                        if log.exists():
                            assert (folder / (tag + ".pt")).is_file()
                            assert (folder / (tag + ".npz")).is_file()
                            assert json.loads(log.read_text().splitlines()[-1])["steps"] == 6144
                            continue
                        print(count, seed, level, tag, flush=True)
                        pending = log.with_suffix(".running")
                        with pending.open("w", encoding="utf8") as stream:
                            s.ref.train(arrays, name, mode, stream)
                        pending.rename(log)
                        print("Completed", count, "elapsed", round(time.perf_counter()-start), flush=True)
    assert count == 72


if __name__ == "__main__":
    main()

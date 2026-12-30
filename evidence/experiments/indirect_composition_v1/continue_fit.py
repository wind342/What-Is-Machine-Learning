"""Separate optimization follow-up on the incompletely fitted Reach2 arm."""
import numpy as np
import torch

from task import OUT
from run import train


if __name__=="__main__":
    torch.backends.mha.set_fastpath_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    with np.load(OUT/"inputs.npz") as archive:
        data = dict(archive)
    with (OUT/"extra.jsonl").open("x",encoding="utf8") as log:
        with torch.cuda.stream(torch.cuda.Stream()):
            train(data,"reach","forward",log,restart=True)

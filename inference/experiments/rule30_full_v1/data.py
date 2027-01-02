"""Create the two endpoints only. Bit j of the integer index is coordinate j."""
from pathlib import Path
import numpy as np

OUT = Path(__file__).resolve().parents[2]/'output'/'rule30_full_v1'


def step(x):
    return np.roll(x,1,axis=1) ^ (x | np.roll(x,-1,axis=1))


def generate():
    x = ((np.arange(65536)[:,None] >> np.arange(16)) & 1).astype(np.uint8)
    y = x
    for _ in range(4):
        y = step(y)
    assert (x @ (1 << np.arange(16)) == np.arange(65536)).all()
    assert np.all(y[0]==0) and np.all(y[-1]==0)
    assert np.unique(y @ (1 << np.arange(16))).size == 56815
    OUT.mkdir(exist_ok=True)
    with (OUT/'endpoints.npz').open('xb') as file:
        np.savez_compressed(file,x=x,y=y)
    print('Index 1', x[1], y[1])


if __name__ == '__main__':
    generate()

"""Reconstruct network-free scores and decisions from the exported spectra with NumPy."""
import numpy as np
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
OUT=HERE/'output'


def walsh(values):
    a=values.copy()
    for j in range(16):
        t=a.reshape(-1,2,1<<j,16,3)
        c,d=t[:,0].copy(),t[:,1].copy()
        t[:,0]=c+d
        t[:,1]=c-d
    return a


def binary(coeff):
    table=coeff.copy()
    for j in reversed(range(16)):
        t=table.reshape(-1,2,1<<j,16)
        t[:,1]^=t[:,0]
    return table


def predict(text,case,continuous=False):
    if len(text)!=16 or not set(text)<={'0','1'}:
        raise ValueError('Expected a 16-bit string')
    word=int(text[::-1],2)
    masks=np.arange(65536)
    with np.load(HERE/'equations.npz') as package:
        coeff=package[case]
    y=np.bitwise_xor.reduce(coeff[(word&masks)==masks],axis=0)
    if not continuous:
        return y
    # The sign of each Walsh term is (-1) to the parity of the selected inputs.
    parity=np.zeros_like(masks)
    for j in range(16):
        parity^=((masks&word)>>j)&1
    c=np.load(OUT/case/'walsh.npy',mmap_mode='r')
    logits=np.tensordot(1-2*parity,c,axes=1)
    assert np.array_equal(logits.argmax(1),y)
    return logits


if __name__=='__main__':
    text=sys.argv[1] if len(sys.argv)>1 else '0000000000000000'
    with np.load(HERE/'equations.npz') as d:
        for case in d.files:
            print(case,''.join(map(str,predict(text,case))))
            if '--scores' in sys.argv:
                print(predict(text,case,True))

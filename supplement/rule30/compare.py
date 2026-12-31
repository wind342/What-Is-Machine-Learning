"""Only this evaluation stage opens the generated targets and archived equations."""
import json
import argparse
import numpy as np
import torch
from path import HERE,OUT,CASES,load
from data import generate
from standalone import walsh,binary


@torch.no_grad()
def direct(model,choices):
    # Full causal forward conditioned on this method's own generated prefix.
    x=(torch.arange(65536,device='cuda')[:,None]>>torch.arange(16,device='cuda'))&1
    tail=torch.tensor(choices[:,:15],device='cuda',dtype=torch.long)
    tokens=torch.cat([x,torch.full_like(x[:,:1],2),tail],dim=1)
    return torch.cat([model(t)[:,16:] for t in tokens.split(512)]).cpu().numpy()


def error(a,b):
    delta=a-b
    return dict(max_abs=float(abs(delta).max()),relative_l2=float(np.linalg.norm(delta)/np.linalg.norm(b)),
                unequal_scores=int((a!=b).sum()))


def compare(case,model,update=False):
    _,expected=generate(case.split("_")[1])
    with np.load(HERE/"equations.npz") as reference:
        coeff=reference[case]
    assert np.array_equal(binary(coeff),expected)
    original=direct(model,expected)
    assert np.array_equal(original.argmax(2),expected)
    folder=OUT/case
    stats=json.loads((folder/'metrics.json').read_text()) if update else {}
    for p in sorted(folder.glob('*.npy')):
        if p.stem in stats or not (p.stem.startswith('gl') or p.stem=='layer'):
            continue
        z=np.load(p).astype(float)
        decoded=z.argmax(2)
        miss=decoded!=expected
        direct_same=direct(model,decoded) if miss.any() else original
        row=dict(wrong_bits=int(miss.sum()),wrong_rows=int(miss.any(1).sum()),
                 separators=int((decoded==2).sum()),special_bit=int(decoded[0,-1]),
                 same_prefix=error(z,direct_same),whole_rollout=error(z,original))
        if decoded.max()<2:
            c=binary(decoded.astype('u1'))
            assert np.array_equal(binary(c),decoded)
            row.update(terms=int(c.sum()),wrong_coefficients=int((c!=coeff).sum()))
        if p.stem=='layer':
            assert not miss.any()
            np.save(folder/'coefficients.u1',c)
            spectrum=walsh(z)/len(z)
            np.save(folder/'walsh',spectrum)
            replay=walsh(np.load(folder/'walsh.npy'))
            assert np.array_equal(replay.argmax(2),expected)
            row.update(standalone=error(replay,original))
        stats[p.stem]=row
        print(case,p.stem,row['wrong_rows'],row['wrong_bits'],row['same_prefix'],flush=True)
    # np.save appends .npy. Binary arrays are independent exports, never copied from reference.
    (folder/'metrics.json').write_text(json.dumps(stats,indent=2))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('cases',nargs='*')
    ap.add_argument('--update',action='store_true')
    args=ap.parse_args()
    for case in args.cases or list(CASES):
        compare(case,load(case).double(),args.update)

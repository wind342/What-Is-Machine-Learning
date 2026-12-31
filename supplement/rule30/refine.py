"""Post hoc quadrature diagnostic on a fixed sample of previously failed inputs."""
import json
import numpy as np
import torch
from path import Path,load,OUT


@torch.no_grad()
def diagnostic(case):
    folder=OUT/case
    target=np.load(folder/'layer.npy')
    previous=np.load(folder/'gl12.npy')
    failed=np.flatnonzero((previous.argmax(2)!=target.argmax(2)).any(1))
    # Include the exceptional all-zero input separately, even when previously correct.
    ids=np.r_[0,np.random.default_rng(101).choice(failed[failed!=0],128,replace=False)]
    x=(torch.tensor(ids,device='cuda')[:,None]>>torch.arange(16,device='cuda'))&1
    rows={}
    for nodes in [12,48,192]:
        op=Path(load(case),nodes,fp64=True)
        pred=torch.cat([op.decode(t) for t in x.split(1024//nodes)]).cpu().numpy()
        assert np.isfinite(pred).all()
        wrong=pred.argmax(2)!=target[ids].argmax(2)
        rows[nodes]=dict(sample_wrong_rows=int(wrong[1:].any(1).sum()),
                         sample_wrong_bits=int(wrong[1:].sum()),
                         zero_input_wrong_bits=int(wrong[0].sum()),
                         zero_input_last=int(pred[0,-1].argmax()))
        print(case,nodes,rows[nodes],flush=True)
    return dict(ids=ids.tolist(),fp64=rows)


if __name__=='__main__':
    all_runs={k:diagnostic(k) for k in ['transformer_A','transformer_B']}
    (OUT/'diagnostic.json').write_text(json.dumps(all_runs,indent=2))

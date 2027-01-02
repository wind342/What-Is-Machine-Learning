"""Replay every input with the native models, no surrogate, gradients or hooks."""
import torch, numpy as np
from train import build, OUT, dataset, digest
from audit import pack

@torch.inference_mode()
def check():
    torch.set_num_threads(2)
    bits=dataset()[0]
    x=torch.tensor(bits,device='cuda',dtype=torch.long)
    all_ids=torch.cat([x,torch.full_like(x,2)],1)
    records,maps=pack()
    assert len(records)==78
    for i,(key,r) in enumerate(records.items(),1):
        m=build(r['arch'],r['seed'])
        assert digest(m)==r['init']
        m.load_state_dict(torch.load(OUT/key/'net.pt',map_location='cpu',weights_only=True))
        m.eval().cuda()
        assert not m.embedding._forward_hooks
        pred=torch.cat([m(v)[:,16:,:2].argmax(-1) for v in all_ids.split(1024)])
        assert np.array_equal(pred.cpu().numpy(),bits[maps[key]]),key
        if i%10==0 or i==len(records):
            print('Verified',i,'of',len(records),flush=True)
if __name__=='__main__':
    check()

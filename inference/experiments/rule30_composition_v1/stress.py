"""Additional budgets belong to separate rows. Do not replace the main run."""
from train import fit,ARCHS,STEPS,dataset,torch
from unittest.mock import patch
import train

if __name__=='__main__':
    bank=dataset()
    torch.set_num_threads(2)
    with torch.cuda.stream(torch.cuda.Stream()):
        # Does the unlabelled two-call discovery replicate?
        for seed in [102,103]:
            for k in [2,4]:
                for arch in ARCHS:
                    fit(arch,seed,'B',k,bank,'',STEPS)
        # Same supervision order as B16 but one call per example.
        with patch.object(train,'BATCH',16):
            for arm,k in [('D',1),('A',16)]:
                for arch in ARCHS:
                    fit(arch,101,arm,k,bank,'_small',STEPS)
        # Long direct fits use a fresh optimizer at the original initial state.
        for k in [8,16]:
            for arch in ARCHS:
                fit(arch,101,'A',k,bank,'_4x',STEPS*4)
        # Recheck the main direct-vs-composed contrast at two other starts.
        for seed in [102,103]:
            for arm,k in [('D',1),('A',2),('A',4),('A',8),('A',16),('C',16)]:
                for arch in ARCHS:
                    fit(arch,seed,arm,k,bank,'',STEPS)

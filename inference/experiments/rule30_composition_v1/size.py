"""Nested start sets at constant calls and label presentations."""
from train import torch, dataset, fit, STEPS, ARCHS

if __name__=='__main__':
    bits,seq,tr,te=dataset()
    torch.set_num_threads(2)
    with torch.cuda.stream(torch.cuda.Stream()):
        for m in [1024,4096]:
            for arm,k in [('D',1),('A',4),('A',16)]:
                for arch in ARCHS:
                    fit(arch,101,arm,k,(bits,seq,tr[:m],te),f'_n{m}',STEPS)

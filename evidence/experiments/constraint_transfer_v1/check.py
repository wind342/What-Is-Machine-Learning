"""Independent checks on the saved masks, complete functions and sample counts."""
from pathlib import Path
import csv, hashlib, json
import numpy as np
out=Path(__file__).resolve().parents[2]/'output/constraint_transfer_v1'
assert hashlib.sha256((out/'design.csv').read_bytes()).hexdigest()=='adc64fe096d274b113978a1cfe52d49d1d0c5218ac817764c541c12047627e7f'
load=lambda n:np.load(out/(n+'.npz'))
design=load('design')
sub=load('subset')
res=json.loads((out/'results.json').read_text())
capacity=list(csv.DictReader((out/'capacity.csv').open()))
assert len(capacity)==16 and all(float(t['worst_margin'])>0 and int(t['complete_tables'])==65536 for t in capacity)
A,P=[np.unique(load(n)['assign']).astype(int) for n in ['sign','pfh']]
def count(f,m,y):
    t=f[(f&m)==y]
    differ=np.bitwise_or.reduce(t^t[0])
    return len(t),65535^(m|differ),t[0]
cases=0
for key in design.files:
    g=design[key].astype(int)
    assert not (g[:,:,0]&g[:,:,2]).any()
    if key.endswith('20'):
        a,b=g[:,0],g[:,1]
        f=A if key=='sign20' else P
        for (m,y,q),(l,t,r) in zip(a,b):
            assert count(f,m,y)[:2]==(20,q) and count(f,l,t)[:2]==(20,0)
            assert q==r and int(q).bit_count()==4
            assert int(m&l).bit_count()==4 and not ((y^t)&m&l)
            assert int(y).bit_count()==int(t).bit_count()
    if key=='equal':
        counts=[]
        for m,y,q in g[:,0]:
            assert count(A,m,y)[:2]==(20,0)
            n,f,_=count(P,m,y)
            assert n==20
            counts.append(int(f).bit_count())
        assert np.bincount(counts).tolist()==[128,512,256,128]
    for name in ['sign','pfh','reach']:
        data=load(name+'_fit' if name!='reach' else name)
        if key not in data:continue
        obs=g[sub[key]] if name=='reach' else g
        t=data[key].astype(int)
        if name!='reach':
            assert np.array_equal(t,load(name)['assign'][data[key+'_state']])
        exact=((t^obs[:,:,1,None])&obs[:,:,0,None])==0
        stats=res[name+'_'+key]
        assert stats['fits']==exact.sum() and t.size==stats['runs']
        cases+=t.size
        if key=='conflict':
            print(name,'first conflict',int(obs[0,0,2]),'fits',int(exact[0].sum()),
                  'ones',int(((t[0][exact[0]]&obs[0,0,2])>0).sum()))
print('Checked',cases,'fit attempts and all matched masks')

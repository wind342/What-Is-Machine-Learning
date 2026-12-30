"""Compare structural predictions with observed spread among exact fits only."""
from census import *
def summary():
    sets=np.load(OUT/'design.npz')
    subset=np.load(OUT/'subset.npz')
    scans={n:np.load(OUT/(n+'.npz'))['scan'].astype(int) for n in ['sign','pfh']}
    ix={int(m)*65536+int(y):i for i,(m,y) in enumerate(scans['sign'][:,:2])}
    def lookup(n,g):
        return scans[n][[ix[int(m)*65536+int(y)] for m,y,_ in g]]
    result={}
    detail=[]
    for name,file in [('sign','sign_fit'),('pfh','pfh_fit'),('reach','reach')]:
        r=np.load(OUT/(file+'.npz'))
        for key in sets.files:
            if key not in r: continue
            idx=subset[key] if name=='reach' else np.arange(len(sets[key]))
            g=sets[key][idx]
            m,y,q=g.transpose(2,0,1)[:,:,:,None]
            pred=r[key].astype(int)
            ok=(pred&m)==y
            spl=np.bitwise_or.reduce(np.where(ok,pred,0),axis=2)^np.bitwise_and.reduce(np.where(ok,pred,65535),axis=2)
            spl[~ok.any(2)]=0
            stats=dict(fits=ok.sum(),runs=ok.size)
            if key.endswith('20'):
                ref=lookup(key[:-2],g[:,0])
                assert np.all(ref[:,2]==20) and np.array_equal(q[:,0,0],ref[:,3])
                ctrl=lookup(key[:-2],g[:,1])
                assert np.all(ctrl[:,2]==20) and not ctrl[:,3].any()
                same=((pred[:,0]^ref[:,4,None])&q[:,0])==0
                stats.update(focus=q.shape[0]*4,split_fixed=C[spl[:,0]&q[:,0,0]].sum(),
                  split_control=C[spl[:,1]&q[:,1,0]].sum(),match4=(ok[:,0]&same).sum(),of=ok[:,0].sum(),
                  match_bits=(C[(~(pred[:,0]^ref[:,4,None]))&q[:,0]]*ok[:,0]).sum())
                if name!='reach':assert stats['match4']==stats['of']
            if key.endswith('switch'):
                pair=ok[:,1]&ok[:,2]
                flip=C[(pred[:,1]^pred[:,2])&q[:,0]]
                f=np.unique(np.load(OUT/(key.split('_')[0]+'.npz'))['assign'].astype(int))
                tables=[]
                for rowset in g:
                    matches=[f[(f&mask)==label] for mask,label,_ in rowset]
                    assert [len(t) for t in matches]==[2,1,1]
                    tables.append([int(t[0]) for t in matches[1:]])
                t=np.array(tables)
                right=(((pred[:,1:]^t[:,:,None])&q[:,1:])==0).all(1)
                stats.update(paired_fits=pair.sum(),pairs=pair.size,flip5=((flip==5)&pair).sum(),
                    directed5=(right&pair).sum(),flips=int(flip[pair].sum()),by_count=np.bincount(flip[pair],minlength=6).tolist(),
                    groups_with_fitted_pair=pair.any(1).sum(),redundant_both=((spl[:,0]&q[:,0,0])==q[:,0,0]).sum())
                if name!='reach':assert stats['directed5']==stats['paired_fits']
            if key in ['conflict','equal']:
                a,b=[lookup(n,g[:,0]) for n in ['sign','pfh']]
                for n,ref in [('sign',a),('pfh',b)]:
                    if name==n:assert not np.any(((pred[:,0]^ref[:,4,None])&ref[:,3,None])[ok[:,0]])
                if key=='conflict':
                    assert np.all(C[q]==1)
                    agree=((pred[:,0]^a[:,4,None])&q[:,0])==0
                    stats.update(match_sign=(agree&ok[:,0]).sum(),match_pfh=(~agree&ok[:,0]).sum(),
                        split=C[spl[:,0]&q[:,0,0]].sum(),covered=ok[:,0].any(1).sum())
                else:
                    assert (a[:,2]==20).all() and (b[:,2]==20).all()
                    stats.update(pfh_fixed=C[b[:,3]].sum(),split_here=C[spl[:,0]&b[:,3]].sum(),
                        split_remaining=C[spl[:,0]&q[:,0,0]&~b[:,3]].sum())
                for d,j in enumerate(idx):
                    detail.append(dict(panel=key,group=j,model=name,observed=int(m[d,0,0]),ones=int(y[d,0,0]),
                        sign_n=a[d,2],pfh_n=b[d,2],sign_fixed=a[d,3],pfh_fixed=b[d,3],
                        sign_yes=a[d,4],pfh_yes=b[d,4],fits=ok[d].sum(),split_mask=int(spl[d,0])))
            print(name,key, json.dumps(stats,default=int))
            result[name+'_'+key]=stats
    table('cross.csv',detail)
    save('results.json',result)
if __name__=='__main__':summary()

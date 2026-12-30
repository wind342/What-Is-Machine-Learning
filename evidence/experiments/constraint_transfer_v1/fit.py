"""Paired parameter flips with exactly the original acceptance schedule."""
from census import *
def fit(g,lookup,width,starts,seed):
    m,y,_=g.transpose(2,0,1)
    n,arms=m.shape
    rng=np.random.default_rng(seed)
    slots=n*starts
    state=np.repeat(rng.integers(1<<width,size=slots),arms)
    j=np.repeat(np.arange(n),starts*arms)*arms+np.tile(np.arange(arms),slots)
    observed,answers=m.ravel()[j],y.ravel()[j]
    def errors(w,i):
        # Cache the network as a function of its weight bits. Only observed
        # predictions are compared and no unobserved labels are ever supplied.
        return C[(lookup[w]&observed[i])^answers[i]].astype(np.int16)
    i=np.arange(len(state))
    cost=errors(state,i)
    best,err=state.copy(),cost.copy()
    steps=np.zeros(len(state),np.int16)
    for t in range(2048):
        i=i[err[i]!=0]
        if not len(i):break
        slot=i//arms
        proposal=state[i]^(1<<rng.integers(width,size=slots)[slot])
        nxt=errors(proposal,i)
        take=(nxt-cost[i])<=-(.08**((t%256)/255))*np.log1p(-rng.random(slots)[slot])
        ids=i[take]
        state[ids]=proposal[take]
        cost[ids]=nxt[take]
        ids=ids[cost[ids]<err[ids]]
        best[ids],err[ids],steps[ids]=state[ids],cost[ids],t+1
    shape=lambda a:a.reshape(n,starts,arms).transpose(0,2,1)
    return shape(best).astype('u4'),shape(steps)
def main():
    sets=np.load(OUT/'design.npz')
    for name,width in [('sign',18),('pfh',14)]:
        lookup=np.load(OUT/(name+'.npz'))['assign'].astype(int)
        results={}
        for key in [name+'20',name+'_switch','conflict','equal']:
            g=sets[key]
            starts=128 if key.endswith('20') else 32
            w,steps=fit(g,lookup,width,starts,102 if starts==128 else 101)
            pred=lookup[w]
            m,y,q=g.transpose(2,0,1)
            ok=(pred&m[:,:,None])==y[:,:,None]
            print(name,key,ok.sum(),ok.size,flush=True)
            results.update({key:pred.astype('u2'),key+'_state':w,key+'_steps':steps})
        np.savez_compressed(OUT/(name+'_fit.npz'),**results)
if __name__=='__main__': main()

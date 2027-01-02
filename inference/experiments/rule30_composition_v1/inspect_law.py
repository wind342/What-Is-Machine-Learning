"""Determine which repeated single-call function the endpoint learners realized."""
from audit import np, bits, seq, compose, mobius, HERE, pack, sys

def anf(table):
    c=mobius(bits[table])
    assert np.array_equal(mobius(c),bits[table])
    return [np.flatnonzero(col).tolist() for col in c.T]

def check(maps):
    ref=seq[:,1]
    rotated=np.roll(bits[ref],8,axis=1)@(1<<np.arange(16))
    assert not np.array_equal(rotated,ref)
    assert np.array_equal(compose(rotated,2),seq[:,2])
    print('Half turn differs after one, two, three:',
          [int(np.sum(compose(rotated,t)!=seq[:,t])) for t in (1,2,3)])
    print('Example input index 1:',ref[1],rotated[1],seq[1,2])
    for seed in (101,102,103):
        key=f'reach2_{seed}_B2'
        v=maps[key]
        masks=anf(v)
        assert masks==anf(ref)
        assert all(masks[i]==sorted([1<<((i-1)%16),1<<i,1<<((i+1)%16),
                                    (1<<i)|(1<<((i+1)%16))]) for i in range(16))
        for k in range(1,17):
            assert np.array_equal(compose(v,k),seq[:,k])
        print(key,'all bits and iterates exact, first bit ANF masks',masks[0])
    # The alternative root can also be applied to any input without the training table.
    assert np.array_equal(compose(rotated,16),seq[:,16])

if __name__=='__main__':
    if '--local' in sys.argv:
        check(pack()[1])
    else:
        with np.load(HERE/'maps.npz') as f:
            check(f)

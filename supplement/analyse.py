"""Read the operator trace and compare with the archived Paper 25 experiments."""
from pathlib import Path
import json
import csv
import numpy as np

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / 'evidence/records/constraint_transfer_v1'
OUT = HERE / 'output'
TRACE = OUT / 'trace.npz'


def agreement(z, p):
    return float((np.sign(z)==np.sign(p)).mean())


def accuracy(z, p):
    return dict(n=z.size, direction=agreement(z,p),
                relative_l2=float(np.linalg.norm(z-p)/np.linalg.norm(z)),
                first_direction=agreement(z[...,0],p[...,0]),
                first_relative_l2=float(np.linalg.norm(z[...,0]-p[...,0])/np.linalg.norm(z[...,0])))


def count(x):
    return int(np.count_nonzero(x))


def events(before, after, prediction):
    event = (after>0) != (before>0)
    guess = (prediction>0) != (before>0)
    return dict(actual=count(event), forecast=count(guess), hit=count(guess&event),
                spurious=count(guess&~event), missed=count(~guess&event))


def effects(z):
    return z[:,0]-z[:,1]


def analyse():
    with np.load(TRACE) as tr:
        z, p, fresh = (tr[k].astype(float) for k in ['margin','predicted','fresh'])
        tables, queries = (tr[k].astype(int) for k in ['tables','queries'])
    actual = np.diff(z,axis=-1)
    observed = np.load(TRACE.parent/'observations.npy')
    assert observed.shape == z.shape[:3]+(97,)
    turn = actual[...,1:] * actual[...,:-1] < 0
    before, after = z[...,:-1], z[...,1:]
    assert np.array_equal((z[...,-1]>0).astype(int),(tables[...,None]>>queries[:,None,None,:])&1)
    overall = dict(full=accuracy(actual,p), current_only=accuracy(actual,fresh),
                   previous_direction=agreement(actual[...,1:],actual[...,:-1]),
                   full_after_first=agreement(actual[...,1:],p[...,1:]),
                   reversed_steps=count(turn),
                   reversal_direction=agreement(actual[...,1:][turn],p[...,1:][turn]),
                   reversal_current_only=agreement(actual[...,1:][turn],fresh[...,1:][turn]),
                   crossings=events(before,after,before+p),
                   paired_increment=accuracy(effects(actual),effects(p)))
    report = {'all':overall}
    trends = []
    visits = []
    departures = []
    examples = []
    start = 0
    for family in ['sign','pfh']:
        k = family+'_switch'
        group = np.load(SRC/'design.npz')[k][:,1:].astype(int)
        stop = start + len(group)
        sl = slice(start,stop)
        model = tables[sl]
        archived = np.load(SRC/'reach.npz')[k][:,1:]
        exact = ((model & group[:,:,0,None]) == group[:,:,1,None]).all(axis=1)
        assert np.array_equal(model,archived)
        fit_history = observed[sl].all(axis=1)
        assert np.array_equal(exact,fit_history[...,-1])
        fits = fit_history[exact]
        functions = np.unique(np.load(SRC/(family+'.npz'))['assign']).astype(int)
        source = np.empty((len(group),2),int)
        for i,case in enumerate(group):
            for arm,(m,y,q) in enumerate(case):
                source[i,arm], = functions[(functions & m)==y]
        codes = (source[:,:,None] >> queries[sl,None,:]) & 1
        assert (codes[:,0]!=codes[:,1]).all()
        sign = 2*codes[:,0]-1
        # Orientation is defined only at analysis time from the two source tables.
        target = np.broadcast_to(sign[:,None], (len(group),16,5))[exact]
        levels = z[sl].transpose(0,2,1,3,4)[exact]
        delta = p[sl].transpose(0,2,1,3,4)[exact]
        shifts = effects(levels)
        directed = shifts*target[...,None] > 0
        switch = (levels[:,0]>0) != (levels[:,1]>0)
        wanted = switch & directed
        joint = fits & wanted.all(axis=1)
        reached = joint.any(axis=1)
        next_levels = levels[...,:-1] + delta
        expected = np.stack((target>0,target<0),axis=1)
        next_match = ((next_levels > 0) == expected[...,None]).all(axis=(1,2))
        at_joint = joint[:,:-1]
        lose_five = at_joint & ~wanted[...,1:].all(axis=1)
        assert np.array_equal(((levels>0)==expected[...,None]).all(axis=(1,2)),wanted.all(axis=1))
        for a,t in np.argwhere(lose_five):
            i,j = np.argwhere(exact)[a]
            for arm in (0,1):
                for h,q in enumerate(queries[start+i]):
                    departures.append(dict(family=family,group=i,seed=101+j,step=t,
                        both_fit_next=int(fits[a,t+1]),label=1-arm,query=f'{q:04b}',
                        before=levels[a,arm,h,t],forecast=next_levels[a,arm,h,t],
                        after=levels[a,arm,h,t+1]))
        for a in np.flatnonzero(reached):
            i,j = np.argwhere(exact)[a]
            steps = np.flatnonzero(joint[a])
            last = int(steps[-1])
            visits.append(dict(family=family,group=i,seed=101+j,first=steps[0],last=last,
                joint_steps=len(steps),both_fit_next=int(fits[a,last+1]) if last<96 else '',
                five_next=int(wanted[a,:,last+1].all()) if last<96 else '',
                five_forecast=int(next_match[a,last]) if last<96 else ''))
        net = effects(delta).cumsum(axis=-1)
        final = shifts[...,-1]
        first = effects(delta)[...,0]
        cum_levels = levels[...,0,None] + delta.cumsum(axis=-1)
        j_switch = (cum_levels[:,0]>0) != (cum_levels[:,1]>0)
        j_wanted = j_switch & (net*target[...,None]>0)
        opp = switch & ~directed
        rec = dict(table_matches=count(model==archived), total_tables=model.size,
                   pairs=exact.size, both_fit=count(exact), probes=target.size,
                   early_sign_vs_final=agreement(first,final),
                   first_pred_positive=count(first>0),last_positive=count(final>0),
                   target_positive=count(target>0),
                   first_aligned=count(first*target>0),final_aligned=count(directed[...,-1]),
                   oriented_switch=count(wanted[...,-1]), opposite_switch=count(opp[...,-1]),
                   no_switch=count(~switch[...,-1]),
                   aligned_all=count(directed[...,-1].all(axis=1)),
                   five_flips=count(switch[...,-1].all(axis=1)),
                   five_directed=count(wanted[...,-1].all(axis=1)),
                   ever_five=count(wanted.all(axis=1).any(axis=1)),
                   ever_joint=count(reached), final_joint=count(joint[:,-1]),
                   joint_then_lost=count(reached & ~joint[:,-1]),
                   joint_fit_steps=count(joint),paired_fit_steps=count(fits),
                   next_from_joint=count(at_joint),lost_five=count(lose_five),
                   lost_five_still_fit=count(lose_five & fits[:,1:]),
                   loss_hit=count(lose_five & ~next_match),
                   loss_false_alarm=count(at_joint & ~lose_five & ~next_match),
                   five_step_hits=count(wanted.all(axis=1)),
                   first_joint_step=int(np.flatnonzero(joint.any(0))[0]) if reached.any() else None,
                   positive_among_flips=count(switch[...,-1] & (target>0)),
                   actual_positive_flips=count(switch[...,-1] & (final>0)),
                   all_signs_unchanged=count((np.sign(first)==np.sign(final)).all(axis=1)),
                   accumulated_effect=accuracy(shifts[...,1:],net),
                   final_effect_sign=agreement(net[...,-1],final),
                   accumulated_final_five=count(j_wanted[...,-1].all(axis=1)),
                   accumulated_final_level_accuracy=float(((cum_levels[...,-1]>0)==(levels[...,-1]>0)).mean()))
        original = json.loads((SRC/'results.json').read_text())[f'reach_{k}']
        for key, old in [('pairs','pairs'),('both_fit','paired_fits'),('five_flips','flip5'),('five_directed','directed5')]:
            assert rec[key] == original[old]
        assert rec['oriented_switch']+rec['opposite_switch'] == original['flips']
        report[family]=rec
        for t in range(1,97):
            trends.append(dict(family=family,step=t,both_final=len(target),
                both_now=count(fits[:,t]), joint=count(joint[:,t]),
                positive=count(shifts[...,t]>0),aligned=count(directed[...,t]),
                aligned_five=count(directed[...,t].all(axis=1)),correct=count(wanted[...,t]),
                opposite=count(opp[...,t]),flips_five=count(switch[...,t].all(axis=1)),
                correct_five=count(wanted[...,t].all(axis=1)),
                local_direction=agreement(shifts[...,t]-shifts[...,t-1],effects(delta)[...,t-1])))
        for a,(i,j) in enumerate(zip(*np.nonzero(exact))):
            for h,query in enumerate(queries[start+i]):
                examples.append(dict(family=family,group=i,seed=101+j,query=f'{query:04b}',
                    source_direction=target[a,h],first_operator=first[a,h],first_effect=shifts[a,h,1],
                    final_label_one_margin=levels[a,0,h,-1],final_label_zero_margin=levels[a,1,h,-1],
                    final_effect=final[a,h],sum_of_local_effects=net[a,h,-1]))
        start=stop
    # Compact observations for independent CPU scoring, with ties preserved.
    np.savez_compressed(OUT/'decisions.npz', actual=np.sign(actual).astype('i1'),
                        predicted=np.sign(p).astype('i1'), fresh=np.sign(fresh).astype('i1'),
                        answers=z>0, forecast=before+p>0, fits=observed,
                        tables=tables.astype('u2'), queries=queries.astype('u1'))
    print(json.dumps(report,indent=2))
    (OUT/'results.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8',newline='\n')
    for path,rows in [(OUT/'steps.csv',trends),(OUT/'visits.csv',visits),
                      (OUT/'departures.csv',departures),(TRACE.parent/'paired.csv',examples)]:
        with path.open('w',newline='',encoding='utf8') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
            w.writeheader()
            w.writerows(rows)


if __name__=='__main__':
    analyse()

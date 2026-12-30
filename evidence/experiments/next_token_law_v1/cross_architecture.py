"""Compare both architectures by identical prompts, decisions and truth tables."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from analyse import save, terms
from compare import compare
from data import D, N, X, data


STAGES = ('base', 'expanded', 'continued')
SUFFIXES = ('', '_expanded', '_continued')


def scored(dr):
    with (dr/'scores.csv').open() as f:
        return {(r['language'], r['seed']): r for r in csv.DictReader(f)}


def main(old, new):
    compare([new/s for s in STAGES], new/'common.csv')
    rows, summaries, formulas = [], [], []
    common = ~data(True)[1]
    for stage, suffix in zip(STAGES, SUFFIXES):
        td = old.with_name(old.name+suffix)
        rd = new/stage
        tm, rm = [json.loads((dr/'meta.json').read_text()) for dr in (td,rd)]
        assert rm['architecture']=='reach2' and rm['active_levels']==5
        for key in ('ring','seeds','steps','batch','expand','total_steps'):
            assert tm.get(key)==rm.get(key)
        with np.load(td/'language.npz') as t, np.load(rd/'language.npz') as r:
            assert set(t.files)==set(r.files) and all(np.array_equal(t[k],r[k]) for k in t.files)
        ring, train, targets = data(stage!='base')
        assert rm['ring']==ring.tolist()
        a, b = scored(td), scored(rd)
        assert set(a)==set(b)
        for key, seed in sorted(a):
            y = targets[key]
            one = dict(stage=stage, language=key, seed=seed, train=train.sum(),
                       held=(~train).sum(), common=common.sum())
            pred, correct = [], []
            for arch, dr, sc in [('transformer',td,a),('reach2',rd,b)]:
                z = np.load(dr/f'{key}_{seed}.npy')
                assert z.shape == (D,N)
                eq = (z==y)
                full = eq.all(axis=1)
                checks = dict(train_exact=full[train].sum(), held_exact=full[~train].sum(),
                              all_exact=full.sum(), held_tokens=eq[~train].sum(),
                              invalid_tokens=(z>1).sum())
                assert all(int(sc[key,seed][name])==value for name,value in checks.items())
                one.update({arch+'_'+k:v for k,v in checks.items()})
                one[arch+'_common_exact'] = full[common].sum()
                one[arch+'_exact_coordinates'] = eq.all(0).sum()
                pred.append(z)
                correct.append(eq)
            same = pred[0]==pred[1]
            shared = (correct[0]&correct[1]).all(0)
            one['same_strings'] = same.all(1).sum()
            one['shared_correct_coordinates'] = shared.sum()
            if shared.any():
                # A Boolean polynomial is unique on the complete Boolean cube.
                polys = [terms(np.where(shared,z,0)) for z in pred]
                assert np.array_equal(*polys)
                if key in ('A','B'):
                    assert polys[0].sum() == 2*shared.sum()
                    assert polys[0][X.sum(1)==1].sum() == 2*shared.sum()
                    for j in np.flatnonzero(shared):
                        indices = np.flatnonzero(polys[0][:,j])
                        assert len(indices)==2
                        u,v = [int(i).bit_length() for i in indices]
                        assert np.array_equal(X[:,u-1]^X[:,v-1],pred[0][:,j])
                        formulas.append(dict(stage=stage,language=key,seed=seed,
                                             position=j+1,input_1=u,input_2=v))
            rows.append(one)
        for group in ('A','B','shuffled'):
            g = [r for r in rows if r['stage']==stage and r['language']==group]
            if not g:
                continue
            assert len(g)==len(tm['seeds'])
            s = dict(stage=stage,language=group,seeds=len(g))
            for arch in ('transformer','reach2'):
                s[arch+'_whole_domain_passes']=sum(int(r[arch+'_all_exact']==D) for r in g)
                for stat, denom in [('train_exact','train'),('held_exact','held'),('common_exact','common')]:
                    s[arch+'_'+stat+'_pct']=round(100*np.mean([r[arch+'_'+stat]/r[denom] for r in g]),6)
            summaries.append(s)
    save(new/'matched.csv',rows)
    save(new/'summary.csv',summaries)
    if formulas:
        save(new/'shared_equations.csv',formulas)


if __name__=='__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('transformer',type=Path)
    ap.add_argument('reach2',type=Path)
    args = ap.parse_args()
    main(args.transformer,args.reach2)

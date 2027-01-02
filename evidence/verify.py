"""CPU replay from recorded outputs. This script never trains or writes data."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
X = ROOT / 'experiments'
R = ROOT / 'records'
FIRST = 'functional_elimination_v1'
MATCH = 'target_determination_v1'
CROSS = 'constraint_transfer_v1'
ATT = 'indirect_composition_multiseed_v1'
LAW = 'next_token_law_v1'
sys.path[:0] = [str(X / name) for name in (FIRST, LAW)]
from experiment import COUNT, forward, score
from data import data
from analyse import terms


def rows(p):
    with p.open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def load(p):
    with np.load(p, allow_pickle=False) as a:
        return dict(a)


def metadata(path):
    return json.loads(path.read_text(encoding='utf8'))


def finite():
    sign = load(R / CROSS / 'sign.npz')
    pfh = load(R / CROSS / 'pfh.npz')
    families = [np.unique(d['assign']).astype(int) for d in [sign, pfh]]
    assert list(map(len, families)) == [2112, 1568]
    info = metadata(R / FIRST / 'results.json')
    for key, tasks in [('example', info['tasks'][:1]), ('sample', info['tasks'][1:])]:
        state = load(R / FIRST / (key+'.npz'))
        assert score(tasks, state, families[0]) == info[key]
    pairs = np.load(R / MATCH / 'pairs.npy').astype(int)
    fitted = load(R / MATCH / 'fits.npz')
    y = forward(fitted['weights']).reshape(480, 128, 2)
    assert np.array_equal(y, fitted['predictions'])
    assert np.array_equal(y & pairs[:, None, :, 0], np.broadcast_to(pairs[:, None, :, 1], y.shape))
    spread = np.bitwise_or.reduce(y, axis=1) ^ np.bitwise_and.reduce(y, axis=1)
    assert (spread[:, 0] & pairs[:, 0, 2] == 0).all()
    assert (spread[:, 1] & pairs[:, 0, 2] == pairs[:, 0, 2]).all()
    assert info['sample']['paired_fit'] == 5922
    assert COUNT[pairs[:, 0, 2]].sum() == 1920
    print('Original sign experiment: 5,922 paired fits. Matched controls split on all 1,920 queries.')

    a, b = [d['scan'].astype(int) for d in (sign, pfh)]
    assert np.array_equal(a[:, :2], b[:, :2])
    joint = (a[:, 2] > 0) & (b[:, 2] > 0)
    disagree = a[:, 3] & b[:, 3] & (a[:, 4] ^ b[:, 4])
    assert joint.sum() == 474352 and COUNT[disagree[joint]].sum() == 1696
    design = load(R / CROSS / 'design.npz')
    sub = load(R / CROSS / 'subset.npz')
    reach = load(R / CROSS / 'reach.npz')
    assert np.array_equal(design['conflict'][:, 0],
                          np.column_stack((a[:, :2], disagree))[disagree != 0])
    first = sub['conflict'][0]
    m, label, q = design['conflict'][first, 0].astype(int)
    assert first == 11 and q == 1 << 10
    for tag, fam, val in zip(('sign','pfh'), families, (0,1)):
        possible = fam[(fam & m) == label]
        displayed = [sum(int(t[f'{i:04b}']) << i for i in range(16))
                     for t in rows(R/'figure4.csv') if t['family'] == tag]
        assert sorted(displayed) == possible.tolist()
        assert ((possible & q) == val*q).all()
    assert ((reach['conflict'][0] & (m|q)) == (label|q)).all()
    witnesses = rows(R/CROSS/'capacity.csv')
    assert len(witnesses) == 16
    assert all(int(w['complete_tables']) == 65536 and int(w['rank']) == 16
               and float(w['worst_margin']) > 0.9997 for w in witnesses)
    print('Figure 4: 1,696 conflicts among 474,352 shared sets. All eleven example rows checked.')

    stats = metadata(R / CROSS / 'results.json')
    for tag, fam in zip(('sign', 'pfh'), families):
        native = load(R / CROSS / (tag+'_fit.npz'))
        for model, predictions in ((tag, native), ('reach', reach)):
            for key in (tag+'20', tag+'_switch'):
                cases = design[key].astype(int)
                if model == 'reach':
                    cases = cases[sub[key]]
                z = predictions[key].astype(int)
                mask, label, query = cases.transpose(2, 0, 1)[:, :, :, None]
                fit = (z & mask) == label
                ref = stats[model+'_'+key]
                assert fit.sum() == ref['fits'] and fit.size == ref['runs']
                if key.endswith('20'):
                    expected = []
                    for obs, target, focus in cases[:, 0]:
                        remaining = fam[(fam & obs) == target]
                        assert len(remaining) == 20 and np.unique(remaining & focus).size == 1
                        expected.append(remaining[0])
                    diff = (z[:, 0] ^ np.array(expected)[:, None]) & query[:, 0]
                    hits = int(((4-COUNT[diff])*fit[:, 0]).sum())
                    assert fit.all()
                    assert hits == ref['match_bits']
                    print(tag, model, 'matched bits:', hits, '/', diff.size*4)
                else:
                    ok = fit[:, 1] & fit[:, 2]
                    correct = ok.copy()
                    for i, case in enumerate(cases):
                        for j in (1, 2):
                            obs, target, focus = case[j]
                            answer, = fam[(fam & obs) == target]
                            correct[i] &= ((z[i, j] ^ answer) & focus) == 0
                    assert (ok.size, ok.sum(), correct.sum()) == (ref['pairs'], ref['paired_fits'], ref['directed5'])
                    print(tag, model, 'directed switches / paired fits:', correct.sum(), '/', ok.sum())


def attention():
    inputs = load(R/ATT/'queries.npz')
    def targets(arr):
        u = arr.astype(int)
        i = np.arange(len(u))
        return u[i, 8+u[i, u[:, 16]]], u[i, u[i, 8+u[:, 16]]]
    f, r = targets(inputs['test_conflict'])
    y, y2 = targets(inputs['test_agree'])
    assert (f != r).all() and (y == y2).all() and len(f) == 8960
    raw = {seed:load(R/ATT/f'seed{seed}.npz') for seed in (101,102,103)}
    results = {}
    for row in rows(X/ATT/'paired.csv'):
        seed, level, name = int(row['seed']), int(row['level']), row['model']
        z = raw[seed]
        prefix = f'd{level:02}_{name}_'
        modes = ['forward','reverse'] if level else ['agree']
        a, b = z[prefix+modes[0]+'_conflict']==f, z[prefix+modes[-1]+'_conflict']==r
        assert (a.sum(), b.sum(), (a & b).sum()) == tuple(int(row[k]) for k in ('forward','reverse','both'))
        assert np.mean([(z[prefix+k+'_agree']==y).sum() for k in modes]) == float(row['agree_mean'])
        results[level, name, seed] = int((a & b).sum())
    assert len(results)==60
    gaps = [np.mean([results[l,'transformer',i]-results[l,'position',i] for i in raw])*100/8960
            for l in (1,4,16,64)]
    assert np.round(gaps,2).tolist()==[75.25,20.96,0.17,0.21]
    print('Figure 5: dynamic minus position (percentage points):', np.round(gaps,2))


def laws():
    matched = rows(X/LAW/'reach2/matched.csv')
    recovered = set()
    for stage in ('base','expanded','continued'):
        _, train, target = data(stage != 'base')
        predictions = {a: load(R/'laws'/f'{a}_{stage}.npz') for a in ('transformer','reach2')}
        hits = dict.fromkeys(predictions,0)
        for row in (r for r in matched if r['stage']==stage):
            name, seed = row['language'], row['seed']
            key = name+'_'+seed
            y = target[name]
            pair = []
            for arch, table in predictions.items():
                z = table[key]
                assert z.shape == (65536,16)
                ok = (z == y).all(axis=1)
                for field, count in [('train_exact',ok[train].sum()),('held_exact',ok[~train].sum()),
                                     ('all_exact',ok.sum()),('invalid_tokens',(z>1).sum())]:
                    assert int(row[arch+'_'+field])==count
                hits[arch] += int(ok.all())
                pair.append(z)
            assert int(row['same_strings']) == (pair[0]==pair[1]).all(1).sum()
            shared = ((pair[0]==y) & (pair[1]==y)).all(0)
            if shared.any():
                polys = [terms(np.where(shared,z,0)) for z in pair]
                assert np.array_equal(*polys)
                for j in np.flatnonzero(shared):
                    idx = np.flatnonzero(polys[0][:,j])
                    assert len(idx)==2 and all(int(i).bit_count()==1 for i in idx)
                    recovered.add((stage,name,seed,int(j+1),*(int(i).bit_length() for i in idx)))
        assert hits == {'transformer': 0 if stage == 'base' else 2, 'reach2': 6}
        print(stage,'whole-domain exact runs:', hits)
    reported = {(t['stage'],t['language'],t['seed'],int(t['position']),int(t['input_1']),int(t['input_2']))
                for t in rows(X/LAW/'reach2/shared_equations.csv')}
    assert recovered==reported
    assert len(matched)==21 and sum(item[:3]==('expanded','B','101') for item in recovered)==16
    print('Figure 6: validated all 42 tables and re-extracted the shared equations.')


def internal():
    root = ROOT/'internal'/'experiments'/'token_law_paths_v1'
    eq = metadata(root/'equations.json')
    assert len(eq) == 8
    x = (np.arange(65536)[:, None] >> np.arange(16)) & 1
    for case, item in eq.items():
        arch, key = case.split('_', 1)
        archived = load(R/'laws'/f'{arch}_expanded.npz')[key]
        out = []
        for rule in item['rules']:
            idx = x[:, rule['columns']] @ (1 << np.arange(len(rule['columns'])))
            table = np.array([rule['table'][str(j)] for j in range(len(rule['table']))])
            out.append(table[idx])
        actual = np.stack(out, axis=1).astype('u1')
        assert np.array_equal(archived, actual)
        assert hashlib.sha256(actual.tobytes()).hexdigest() == item['digest']
    data = rows(root/'first_symbol.csv')
    assert len(data) == 12
    for case, removed in [('reach2_B_101',32670),('reach2_B_202',29139),
                          ('transformer_B_101',32824),('transformer_B_202',33894)]:
        cuts = {r['cut']:r for r in data if r['case']==case}
        early, late = ('projection','separator2') if case.startswith('reach2') else ('attention1','block1')
        assert int(cuts[early]['reverse']) == 65536
        assert int(cuts[late]['reverse_opposite']) == int(cuts[late]['retain']) == 65536
        assert int(cuts[late]['remove']) == removed
        for row in cuts.values():
            for k in ('remove','retain','reverse'):
                assert sum(int(row[k+s]) for s in ('','_opposite','_invalid')) == int(row['total']) == 65536
        group = [r for r in rows(root/'cuts.csv') if r['case']==case and r['cut'] in ('pfh5','ffn2')]
        assert len(group)==16 and sum(int(r['keep']) for r in group)==8192
        assert 48.67 <= round(100*sum(int(r['remove']) for r in group)/8192,2) <= 52.33
    print('8,388,608 decisions match. Table 3 and sixteen-output intervention records checked.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Run Python without -O to enable assertions.')
    for entry in (ROOT/'SHA256SUMS.txt').read_text().splitlines():
        digest, name = entry.split('  ',1)
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=digest:
            raise ValueError(name)
    finite()
    attention()
    laws()
    internal()
    import subprocess
    subprocess.run([sys.executable, "-B", str(ROOT/"transport"/"supplement.py")], check=True)
    print('All checks passed.')

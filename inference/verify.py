"""Check the release, then rescore archived decisions on CPU. No network or training."""
import csv
import hashlib
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

HOME = Path(__file__).resolve().parent
EXP = HOME / 'experiments'
SEEDS = (101, 102, 103)
ARCHS = ('reach2', 'transformer')


def check_files():
    rows = (HOME / 'SHA256SUMS.txt').read_text(encoding='utf8').splitlines()
    for line in rows:
        expected, name = line.split('  ', 1)
        p = (HOME / name).resolve()
        if HOME not in p.parents or hashlib.sha256(p.read_bytes()).hexdigest() != expected:
            raise ValueError(f'File differs from release: {name}')
    print(f'Integrity: {len(rows)} files match SHA-256.', flush=True)


def run(script):
    path = HOME/script
    env = dict(os.environ, PYTHONOPTIMIZE='0')
    p = subprocess.run([sys.executable, '-B', '-X', 'utf8', str(path)], cwd=HOME,
                       capture_output=True, encoding='utf8', env=env)
    if p.returncode or '--verbose' in sys.argv:
        print(p.stdout, p.stderr)
    p.check_returncode()
    print('PASS', script, flush=True)


def rows(name):
    with (EXP / name).open(encoding='utf8', newline='') as fp:
        return list(csv.DictReader(fp))


def walks():
    sys.path.insert(0, str(EXP / 'implicit_context_v1'))
    from streams import check
    a, b, pairs = check()
    assert (len(a), len(b), len(pairs)) == (704, 2860, 396)
    cases = np.vstack((a, b)).astype(int)
    assert np.array_equal((cases[:,6]+cases[:,7]-cases[:,2]) % 11, cases[:,11])
    main = rows('implicit_context_v1/results.csv')
    extra = rows('implicit_coverage_v1/scores.csv')
    for j, arch in enumerate(ARCHS):
        scores = [np.mean([float(r['one']) for r in main if r['arm']==arm and r['arch']==arch])
                  for arm in ('B','C')]
        assert np.allclose(scores, [(20.60,89.82),(25.68,76.23)][j], atol=.005, rtol=0)
        runs = [r for r in extra if r['run']=='r3_C_x3' and r['arch']==arch]
        assert len(runs)==3 and all(int(r['pairs_correct'])==396 for r in runs)
        extended = np.mean([float(r['balanced_percent']) for r in runs])
        assert abs(extended - (99.994,99.906)[j]) < .0005
        print(f'{arch}: reshuffled {scores[0]:.2f}% / coherent {scores[1]:.2f}% / extended {extended:.3f}%')
    short = [r for r in rows('context_scratch_v1/scores.csv') if r['context']=='short']
    assert len(short)==42 and all(int(r['twins'])==0 for r in short)
    with np.load(EXP/'inference_draft_v1/held.npz',allow_pickle=False) as d:
        predicted = np.stack([d[f'reach2_{s}_full_direct__site_append_1'] for s in SEEDS])
        assert predicted.shape==(3,3564)
        assert (predicted==cases[:,11]).sum()==0
        assert (predicted==cases[:,12]).sum()==10679
    print('Masked histories: 0 pairs solved by any of 42 fits. Second call: site 12 = 0, site 13 = 10,679 / 10,692.')


def rings():
    table = rows('rule30_composition_v1/results.csv')
    for arch in ARCHS:
        for seed in SEEDS:
            group = {r['model']:r for r in table if r['arch']==arch and int(r['seed'])==seed and r['budget']=='main'}
            key = f'{arch}_{seed}_'
            direct, four = group[key+'A16'], group[key+'A4']
            assert int(direct['held'])==0
            assert int(four['full'])==int(four['iterated_to_16'])==65536
            assert direct['train_calls']==four['train_calls']=='524288'
    with np.load(EXP/'rule30_composition_v1/maps.npz',allow_pickle=False) as d:
        assert len(d.files)==78
    print('Rule 30: 78 maps. Direct span 16: 0 / 1,024 held. Span 4 iterated four times: 65,536 / 65,536 in all six fits.')


def tables():
    m = {r['model']:r for r in rows('scratchpad_nonuniqueness_v1/models.csv')}
    assert [int(m[f'adam_{s}']['natural']) for s in SEEDS]==[2304,2181,2274]
    assert [int(m[f'free_{s}']['best_from_first']) for s in SEEDS]==[1490,1039,1259]
    assert [int(m[f'free_{s}']['ceiling_g_t']) for s in SEEDS]==[1323,1222,1089]
    with np.load(EXP/'scratchpad_nonuniqueness_v1/decisions.npz',allow_pickle=False) as d:
        for s in SEEDS:
            assert np.array_equal(d[f'free_{s}_answer'],d['y'])
        k = 'joint_transformer_103'
        assert np.array_equal(d[k+'_force'][:,:4],d['x'][:,4:8])
        assert np.array_equal(d[k+'_write'], d['x'][np.arange(2304),d['x'][:,8]])
    print('Tables: 3 exact fits. Incompatible rows after exhaustive renaming: 533, 684, 688. Supervised replacements: 9,216 / 9,216.')


if __name__ == '__main__':
    if not __debug__:
        sys.exit('Run without -O or -OO to enable all checks.')
    check_files()
    for lab, scripts in [
        ('implicit_context_v1', ['audit']),
        ('implicit_coverage_v1', ['audit']),
        ('context_scratch_v1', ['audit', 'uses']),
        ('inference_draft_v1', ['audit']),
        ('rule30_composition_v1', ['audit','inspect_law']),
        ('scratchpad_nonuniqueness_v1', ['verify']),
    ]:
        for script in scripts:
            run(f'experiments/{lab}/{script}.py')
    run('manuscript/training_inference_v5/records.py')
    walks()
    rings()
    tables()
    print('PASS: Paper 27 decision replay and figure data.')

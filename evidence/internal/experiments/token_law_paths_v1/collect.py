"""Collect small auditable summaries. Only complete reductions are exported."""
import csv
import json
import hashlib
import numpy as np
from decode import CASES, OUT, HERE, name, prompts, source
from inspect_paths import evaluate
from interaction import simplify


def write(filename, records):
    with (HERE/filename).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(records)


def read(key):
    return json.loads((OUT/f'{key}.json').read_text())


def main():
    summary, singles, routes, cuts, impacts, interventions = [], [], [], [], [], []
    export = {}
    for case in CASES:
        key = name(case)
        result = read(key+'_test')
        x, train = prompts(case)
        y = np.load(OUT/(key+'.npy'))
        original = np.load(source(*case).with_suffix('.npy'))
        record = read(key)
        assert (original!=y).sum()==record['mismatched_tokens']
        with np.load(source(*case).parent/'language.npz') as data:
            correct = data[case[1]]
        assert train.sum()==16384 and len(train)==65536
        p = result['paths']['96']
        rules = [simplify(r) for r in p['rules']]
        pred = evaluate(x, rules)
        assert (pred==y).all(1).sum()==result['formula_matches']
        exact = np.array_equal(original, correct)
        if exact:
            assert np.array_equal(pred, original)
            assert all(simplify(a)==b for a,b in zip(result['paths']['24']['rules'], rules))
            export[key] = dict(rules=rules, digest=hashlib.sha256(original.tobytes()).hexdigest())
        record.update(archived_exact=int((original==correct).all(1).sum()),
                      error24=result['paths']['24']['relative_error'], error96=p['relative_error'],
                      history_share=p['history_share'], two_raw=sum(len(r['columns'])==2 for r in p['rules']),
                      two_reduced=sum(len(r['columns'])==2 for r in rules),
                      exact_coordinates=result['exact_coordinates'], uncovered=result['uncovered'],
                      formula_matches=result['formula_matches'], formula_correct=result['formula_correct'])
        summary.append(record)
        response = np.abs(np.load(OUT/f'{key}_96.npz')['ig']).mean(0)
        for j, vec in enumerate(response):
            impacts.append(dict(case=key, decision=j+1, order=' '.join(str(i+1) for i in p['rules'][j]['columns']),
                                **{f'x{i+1}':float(vec[i]) for i in range(16)},
                                **{f'y{i+1}':float(vec[17+i]) for i in range(15)}))
            interventions.append(dict(case=key, decision=j+1,
                                      **{k:v[j] for k,v in result['changes'].items()}))
        cuts.extend(read(key+'_reduced'))
        if case[1]=='B' and case[2] in (101,202):
            singles.extend(read(key+'_single'))
            if case[0]=='transformer':
                routes.extend(read(key+'_route'))
    write('summary.csv', summary)
    write('responses.csv', impacts)
    write('prefixes.csv', interventions)
    write('single.csv', singles)
    write('routes.csv', routes)
    write('cuts.csv', cuts)
    write('precision.csv', read('precision'))
    (HERE/'equations.json').write_text(json.dumps(export, separators=(',',':'))+'\n')
    print('Full-domain reductions:', *export)


if __name__ == '__main__':
    main()

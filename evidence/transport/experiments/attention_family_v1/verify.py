"""Check saved witnesses without importing the constructor or the experiments."""
import csv
import itertools
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
with (ROOT/'tables.csv').open(encoding='utf-8') as f:
    rows = list(csv.DictReader(f))
assert [r['truth_table'] for r in rows] == [format(i,'08b') for i in range(256)]
families = {}
for mode in ('fixed1','dynamic1','fixed2','dynamic2'):
    family = set()
    for row in rows:
        if not row[mode]:
            continue
        t = row['truth_table']
        sign, *branches = json.loads(row[mode])
        assert sign in (-1,1) and len(branches)==2
        if mode.startswith('fixed'):
            assert branches[0][0]==branches[1][0]
        for q,a,b in itertools.product(range(2), repeat=3):
            d,offset,*hinges = branches[q]
            assert d in (-1,1) and len(hinges)==int(mode[-1])
            z = (3-d)*a+(3+d)*b
            score = z+offset-2*max(0,z-hinges[0])
            if len(hinges)==2:
                score += 2*max(0,z-hinges[1])
            assert sign*score*(2*int(t[4*q+2*a+b])-1)>0
        family.add(t)
    families[mode]=family
    if mode.endswith('1'):
        # A convex logit forbids 010 on every increasing triple.
        # A concave logit forbids 101. Both queries share curvature.
        upper=set()
        for t in (r['truth_table'] for r in rows):
            def possible(x,y,forbidden):
                for q,swap in enumerate([x,y]):
                    seq=t[4*q:4*q+4]
                    if swap:
                        seq=seq[0]+seq[2]+seq[1]+seq[3]
                    if tuple(forbidden) in itertools.combinations(seq,3):
                        return False
                return True
            if any(possible(x,y,bad) for x,y,bad in itertools.product((0,1),(0,1),('010','101'))
                   if mode.startswith('dynamic') or x==y):
                upper.add(t)
        assert family==upper
    else:
        assert len(family)==256
    print(mode,len(family))
target='00110101'
assert families['dynamic1']-families['fixed1']=={
    x+y for x in ('0011','1100') for y in ('0101','1010')} | {
    y+x for x in ('0011','1100') for y in ('0101','1010')}
assert families['fixed1']<families['dynamic1']
for i in range(8):
    flip=target[:i]+str(1-int(target[i]))+target[i+1:]
    assert flip in families['fixed1'] and target not in families['fixed1']
    assert {target,flip} <= families['dynamic1']

with (ROOT/'original.csv').open(encoding='utf-8') as f:
    results=list(csv.DictReader(f))
assert len(results)==16
assert {(r['order'],r['model'],r['split']) for r in results}==set(itertools.product(
    ('forward','reverse'),('dynamic','position'),
    ('train_agree','train_conflict','test_agree','test_conflict')))
for r in results:
    assert int(r['correct'])==int(r['total'])==(8960 if r['split'].startswith('test') else 114688)
    assert int(r['parameters'])==140456 and float(r['min_margin'])>0
print('Full-size strict wins',sum(int(r['correct']) for r in results),
      'minimum margin',min(float(r['min_margin']) for r in results))

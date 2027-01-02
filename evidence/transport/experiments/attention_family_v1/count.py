"""Exact binary decisions. Run in a clean directory without the output CSVs."""
import csv
import itertools as it
import json
from math import exp, log
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BITS = tuple(it.product(range(2), repeat=2))
TARGET = ''.join(str(pair[q]) for q in range(2) for pair in BITS)
ALL = {format(i, '08b') for i in range(256)}
ORDERS = ((0, 1, 2, 3), (0, 2, 1, 3))


def upper(dynamic, width):
    # For width one the sign of v fixes the curvature at BOTH queries.
    if width == 2:
        return ALL
    tables = set()
    for low in '01':  # whichever sign must form an interval
        for a, b in it.product(ORDERS, repeat=2):
            if not dynamic and a != b:
                continue
            for table in ALL:
                def interval(q, order):
                    s = ''.join(table[4*q+i] for i in order)
                    other = '1' if low == '0' else '0'
                    return other not in s.strip(other)
                if interval(0, a) and interval(1, b):
                    tables.add(table)
    return tables


def patterns(width, sign, direction):
    # z=6*softmax((0,+/-log(2))) @ [a,b], exactly.
    freq = (1, 2) if direction == 1 else (2, 1)
    zz = [2*(freq[0]*a+freq[1]*b) for a,b in BITS]
    result = {}
    for centers in it.combinations_with_replacement(range(-1, 8), width):
        for bias in range(-15, 16):
            scores = [sign*(z+bias+sum((-2 if i==0 else 2)*max(z-c,0)
                                         for i,c in enumerate(centers))) for z in zz]
            if 0 not in scores:
                s = ''.join(str(int(v>0)) for v in scores)
                result.setdefault(s, (direction, bias, *centers))
    return result


def construct(width, dynamic):
    found = {}
    for sign in (1, -1):
        rows = {d: patterns(width, sign, d) for d in (1, -1)}
        for a, b in it.product(rows, repeat=2):
            if not dynamic and a != b:
                continue
            for x, y in it.product(rows[a], rows[b]):
                found.setdefault(x+y, [sign, rows[a][x], rows[b][y]])
    return found


def replay(params, dynamic):
    sign, *rows = params
    result = ''
    for q, (a,b) in it.product(range(2), BITS):
        query = rows[q][0] if dynamic else (rows[0][0]+rows[1][0])/2
        weights = [exp(query*k) for k in (0, log(2))]
        z = sum(x*6*w for x,w in zip((a,b), weights))/sum(weights)
        _, bias, *centers = rows[q]
        h = sign*(z+bias)
        for c,v in zip(centers, (-2,2)):
            h += sign*v*max(0,z-c)
        assert abs(h) > 0.99
        result += str(int(h>0))
    return result


def distance(x):
    return sum(i!=j for i,j in zip(x,TARGET))


def main():
    certificates = {}
    for width in (1,2):
        for dynamic in (False,True):
            key = ('dynamic' if dynamic else 'fixed')+str(width)
            found = construct(width,dynamic)
            bound = upper(dynamic,width)
            assert set(found)==bound, (key,len(found),len(bound),sorted(bound-set(found))[:4])
            for table,w in found.items():
                assert replay(w,dynamic)==table
            print(key, len(found), 'target', TARGET, 'best', 8-min(map(distance,found)),
                  'survivors by one omitted label',
                  [sum(t[:i]+t[i+1:]==TARGET[:i]+TARGET[i+1:] for t in found) for i in range(8)])
            certificates[key]=found
        sta,dyn=certificates['fixed'+str(width)],certificates['dynamic'+str(width)]
        print('added',len(dyn.keys()-sta.keys()), 'lost',len(sta.keys()-dyn.keys()))
    with (ROOT/'tables.csv').open('x',newline='',encoding='utf-8') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow(['truth_table',*certificates])
        for t in sorted(ALL):
            writer.writerow([t,*[json.dumps(c[t],separators=(',',':')) if t in c else ''
                                 for c in certificates.values()]])


if __name__=='__main__':
    main()

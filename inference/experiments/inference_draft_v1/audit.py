"""CPU recount. Save held choices separately for replay without checkpoints."""
import csv
import io
import json
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "output" / HERE.name
sys.path.insert(0, str(HERE.parent / 'implicit_context_v1'))
from streams import check, testset, ARCHS, SEEDS, K, N


def table(name, rows, save):
    s = io.StringIO()
    writer = csv.DictWriter(s, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    p = HERE / (name + ".csv")
    if save:
        with p.open("x", newline="") as f:
            f.write(s.getvalue())
    else:
        assert p.read_text() == s.getvalue(), p


def main():
    save = '--save' in sys.argv
    original = save or '--full' in sys.argv
    a, b, pairs = check()
    held = np.vstack([a, b])
    assert (len(a), len(b), len(pairs)) == (704, 2860, 396)
    train = np.vstack([testset(i,'train') for i in (4,5)])
    assert not set(map(bytes, train[:, :N])) & set(map(bytes, held[:, :N]))
    transfer = testset(6, 'transfer')
    meta = (OUT if save else HERE) / 'meta.json'
    hashes = json.loads(meta.read_text())['weights']
    assert len(hashes) == len(set(hashes.values())) == 12
    archive, rows, summaries, masks = {}, [], [], {}
    pack = save or '--pack-transfer' in sys.argv
    original = original or pack
    def score(correct):
        return float(50*(correct[:len(a)].mean()+correct[len(a):].mean()))

    if not original:
        with np.load(HERE / 'held.npz') as raw:
            archive = dict(raw)
        with np.load(HERE / 'transfer.npz') as raw:
            masks = dict(raw)
    for source in ('direct','stream'):
        parent = 'context_scratch_v1' if source == 'direct' else 'implicit_context_v1'
        with np.load(HERE.parent / parent / 'decisions.npz') as ref:
            for arch in ARCHS:
                summary = {}
                for seed in SEEDS:
                    key = f'{arch}_{seed}_' + ('full_direct' if source == 'direct' else 'C')
                    if original:
                        with np.load(OUT / (key+'.npz')) as raw:
                            values = dict(raw)
                        d = {k[7:]:np.concatenate((z,values['held5__'+k[7:]]))
                             for k,z in values.items() if k.startswith('held4__')}
                        trans = {k[6:]:z for k,z in values.items() if k.startswith('new6__')}
                        if save:
                            archive.update({key+'__'+k:z for k,z in d.items()})
                    else:
                        d = {k[len(key)+2:]:z for k,z in archive.items() if k.startswith(key+'__')}
                    if source == 'direct':
                        assert hashes[key] == str(ref[key+'__state'])
                        orig = np.concatenate([ref[key+'__p'+str(i)] for i in (2,3)])
                        assert np.all(d['length'] <= 4) and np.all((d['bit_writes']>=13)&(d['bit_writes']<=14))
                        for j in (0,1,2,4):
                            idx = d['length']==j
                            assert np.array_equal(d['optional'][idx], d['direct' if not j else f'bit_append_{j}'][idx])
                    else:
                        orig = np.concatenate([ref[key+'_'+k][:,16] for k in ('held4','held5')])
                    assert np.array_equal(d['direct'], orig)
                    assert np.array_equal(d['site_writes'][:,0], orig)
                    base = orig == held[:,N]
                    own = [k for k in d if '_reread_' in k or '_append_' in k]
                    assert all(score(d[k]==held[:,N])<=score(base) for k in own)
                    if source == 'direct':
                        assert not d['length'].any()
                        if original:
                            masks[key+'__length'] = trans['length']
                        print(key, 'six-beat drafts used', int((masks[key+'__length']>0).sum()))
                    for method,z in sorted(d.items()):
                        if z.ndim == 2 or method == 'length':
                            continue
                        assert z.shape == (3564,) and z.max() < K
                        ok = z == held[:,N]
                        fix, lost = int((ok&~base).sum()), int((base&~ok).sum())
                        assert ok.sum() - base.sum() == fix - lost
                        i,j = pairs.T
                        later = score(z == held[:,N+int(method[-1])]) if method.startswith('site_append_') else None
                        chosen = int((d['length']>0).sum()) if method=='optional' else None
                        tag = key+'__'+method
                        if original:
                            masks[tag] = np.packbits(trans[method] == transfer[:,N])
                        new6 = int(np.unpackbits(masks[tag],count=len(transfer)).sum())
                        scores = dict(held=score(ok), correct4=int(ok[:len(a)].sum()),correct5=int(ok[len(a):].sum()),
                                      fixed=fix,broken=lost,both=int((ok[i]&ok[len(a)+j]).sum()),new6=new6,
                                      transfer=100*new6/len(transfer),later=later,used=chosen)
                        rows.append(dict(key=key,method=method,**{k:round(v,6) if v is not None else '' for k,v in scores.items()}))
                        summary.setdefault(method,[]).append(scores)
                for m,rs in summary.items():
                    assert len(rs)==3
                    totals={k:('' if rs[0][k] is None else sum(r[k] for r in rs) if k in ('fixed','broken','used')
                               else round(float(np.mean([r[k] for r in rs])),5)) for k in rs[0]}
                    summaries.append(dict(source=source,arch=arch,method=m,**totals))
                    if m in ('direct','optional','bit_append_2','site_append_2','site_reread_2'):
                        print(source,arch,m,totals['held'],totals['fixed'],totals['broken'],totals['used'])
    table('scores',rows,save)
    table('summary',summaries,save)
    if save:
        with (HERE / 'held.npz').open('xb') as f:
            np.savez_compressed(f,**archive)
        with (HERE / 'meta.json').open('x') as f:
            f.write(meta.read_text())
    if pack:
        with (HERE / 'transfer.npz').open('xb') as f:
            np.savez_compressed(f,**masks)
    print('Checked',len(rows),'rows. Transfer counts', 'from raw choices' if original else 'from packed hit masks')


if __name__ == '__main__':
    main()

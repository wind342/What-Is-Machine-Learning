"""No model or third-party dependency. Prompt bits are written in sequence order."""
import hashlib
import json
from pathlib import Path
import sys

EQUATIONS = json.loads(Path(__file__).with_name('equations.json').read_text())


def answer(bits, case):
    if len(bits)!=16 or set(bits)-set('01'):
        raise ValueError('Expected a string of sixteen binary digits.')
    out = []
    for rule in EQUATIONS[case]['rules']:
        code = sum(int(bits[j]) << i for i,j in enumerate(rule['columns']))
        out.append(str(rule['table'][str(code)]))
    return ''.join(out)


def verify():
    assert len(EQUATIONS)==8
    for case, data in EQUATIONS.items():
        digest = hashlib.sha256()
        for row in range(65536):
            bits = f'{row:016b}'[::-1]
            digest.update(bytes(map(int, answer(bits, case))))
        assert digest.hexdigest()==data['digest'], case
        print(case, '65536 OK')


if __name__ == '__main__':
    if len(sys.argv)>1:
        for key in EQUATIONS:
            print(key, answer(sys.argv[1], key))
    else:
        verify()

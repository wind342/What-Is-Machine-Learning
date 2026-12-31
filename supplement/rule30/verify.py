"""Exhaustively test the published equations on CPU. No torch or network access."""
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from compact import evaluate
from data import generate
from standalone import binary

HERE = Path(__file__).resolve().parent


def main():
    if not __debug__:
        raise RuntimeError("Run without -O to keep the checks enabled.")
    for line in (HERE / "SHA256SUMS.txt").read_text().splitlines():
        digest, path = line.split("  ", 1)
        assert hashlib.sha256((HERE / path).read_bytes()).hexdigest() == digest, path
    with ZipFile(HERE / "Rule30_compact.zip") as z:
        for name in ("compact.py", "compact.json"):
            assert z.read(name) == (HERE / name).read_bytes()
    formulas = json.loads((HERE / "compact.json").read_text())
    stats = json.loads((HERE / "results.json").read_text())["cases"]
    cases = {a + "_" + t for a in ("reach2", "transformer") for t in "AB"}
    assert set(formulas) == set(stats) == cases
    assert len({tuple(c["shared"]) for c in formulas.values()}) == 1
    with np.load(HERE / "equations.npz", allow_pickle=False) as coeffs:
        assert set(coeffs.files) == cases
        for case in sorted(cases):
            _, target = generate(case[-1])
            table = binary(coeffs[case])
            assert np.array_equal(table, target)
            # Use the scalar evaluator exactly as it runs in the downloadable ZIP.
            output = np.fromiter((evaluate(i, formulas[case]) for i in range(65536)), dtype=np.int64)
            assert np.array_equal(output, target @ (1 << np.arange(16)))
            mode = stats[case]["compact"]["source"]
            for method in (mode, "layer"):
                row = stats[case][method]
                assert row["wrong_bits"] == row["wrong_coefficients"] == 0
                assert row["terms"] == int(coeffs[case].sum())
            assert len(formulas[case]["shared"]) == 54
            assert formulas[case]["extra"] == ([] if case.endswith("_A") else [[15, 65535]])
            print(case, "65536/65536 prompts,", int(coeffs[case].sum()), "terms")
        for arch in ("reach2","transformer"):
            changed = coeffs[arch+"_A"] ^ coeffs[arch+"_B"]
            assert changed[:, -1].all() and not changed[:, :-1].any()
    print("All 4,194,304 decisions match. To recompute the integrals use run.py.")


if __name__ == "__main__":
    main()

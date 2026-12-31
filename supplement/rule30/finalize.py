"""Compress the separately extracted laws, then exhaustively verify the compact replay."""
import json
import numpy as np
from compact import evaluate
from standalone import binary, HERE, OUT


def compress(table):
    # Complement the inputs and align every polynomial to output position zero.
    c = binary(table[::-1].copy())
    masks = np.arange(len(table))
    cols = []
    for j in range(16):
        rotate = ((masks << j) | (masks >> (16-j))) & 65535
        cols.append(c[rotate, j])
    core = np.flatnonzero(np.stack(cols).sum(0) > 8)
    residual = c.copy()
    for j in range(16):
        rotate = ((core << j) | (core >> (16-j))) & 65535
        residual[rotate, j] ^= 1
    return dict(shared=core.tolist(), extra=np.argwhere(residual.T).tolist())


def main():
    report, compact, laws = {}, {}, {}
    for arch in ("reach2", "transformer"):
        for arm in ("A", "B"):
            case = arch + "_" + arm
            folder = OUT / case
            stats = json.loads((folder/"metrics.json").read_text())
            source = "gl12" if arch == "reach2" else "gl48"
            table = np.load(folder/(source+".npy")).argmax(2).astype("u1")
            assert table.max() < 2
            laws[case] = binary(table)
            assert stats[source]["wrong_coefficients"] == stats["layer"]["wrong_coefficients"] == 0
            assert np.array_equal(laws[case], np.load(folder/"coefficients.u1.npy"))
            for mode, row in stats.items():
                if row["wrong_bits"] == 0:
                    assert np.array_equal(binary(np.load(folder/(mode+".npy")).argmax(2).astype("u1")), laws[case])
            formula = compact[case] = compress(table)
            replay = np.fromiter((evaluate(i, formula) for i in range(65536)), dtype=np.uint32)
            expected = table @ (1 << np.arange(16))
            assert np.array_equal(replay, expected)
            stats["compact"] = dict(source=source, core=len(formula["shared"]), extra=formula["extra"],
                                    wrong_rows=int((replay != expected).sum()))
            report[case] = stats
            print(case, stats["compact"], flush=True)
    for arm in ("A", "B"):
        assert compact["reach2_"+arm] == compact["transformer_"+arm]
    diag = json.loads((OUT/"diagnostic.json").read_text())
    results = dict(cases=report, diagnostic=diag)
    np.savez_compressed(OUT/"equations.npz", **laws)
    for name, payload in [("compact", compact), ("results", results)]:
        (OUT/(name+".json")).write_text(json.dumps(payload, indent=2)+"\n")


if __name__ == "__main__":
    main()

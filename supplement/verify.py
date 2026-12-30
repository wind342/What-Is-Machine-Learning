"""Score the released decision records with NumPy, without training."""
import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "evidence" / "records" / "constraint_transfer_v1"


def rows(name):
    with (HERE / name).open(encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream))


def verify():
    summary = json.loads((HERE / "results.json").read_text(encoding="utf8"))
    with np.load(HERE / "decisions.npz", allow_pickle=False) as records:
        actual, predicted, fresh, answers, forecast, fitted, tables, queries = (
            records[key] for key in ("actual", "predicted", "fresh", "answers",
                                     "forecast", "fits", "tables", "queries"))
    assert actual.shape == predicted.shape == fresh.shape == forecast.shape == (385, 2, 16, 5, 96)
    assert answers.shape == (385, 2, 16, 5, 97) and fitted.shape == (385, 2, 16, 97)
    assert np.array_equal(answers[:, 0, ..., 0], answers[:, 1, ..., 0])
    overall = summary["all"]
    assert actual.size == overall["full"]["n"]
    for name, guess in [("full", predicted), ("current_only", fresh)]:
        score = (actual == guess).mean()
        assert score == overall[name]["direction"]
        print(f"{name}: {score:.4%} of {actual.size:,} directions")
    before = answers[..., :-1]
    changed = before != answers[..., 1:]
    called = before != forecast
    assert np.all(actual[changed] == np.where(before[changed], -1, 1))
    assert np.all(predicted[called] == np.where(before[called], -1, 1))
    assert overall["crossings"] == dict(actual=changed.sum(), forecast=called.sum(),
        hit=(changed & called).sum(), missed=(changed & ~called).sum(),
        spurious=(~changed & called).sum())
    steps = rows("steps.csv")
    visits = rows("visits.csv")
    departures = rows("departures.csv")
    start = 0
    for family in ("sign", "pfh"):
        key = family + "_switch"
        report = summary[family]
        with np.load(SOURCE / "design.npz") as design, np.load(SOURCE / "reach.npz") as archive:
            design_rows = design[key][:, 1:].astype(int)
            archived = archive[key][:, 1:]
        with np.load(SOURCE / (family + ".npz")) as src:
            functions = np.unique(src["assign"]).astype(int)
        stop = start + len(design_rows)
        sl = slice(start, stop)
        assert np.array_equal(tables[sl], archived)
        mask, labels, probes = design_rows.transpose(2, 0, 1)
        assert np.array_equal(probes[:, 0], probes[:, 1])
        query = queries[sl].astype(int)
        assert np.array_equal((1 << query).sum(axis=1), probes[:, 0])
        bits = (archived.astype(int)[..., None] >> query[:, None, None, :]) & 1
        assert np.array_equal(bits, answers[sl][..., -1])
        final = (archived & mask[..., None]) == labels[..., None]
        assert np.array_equal(final, fitted[sl][..., -1])
        expected = np.empty((len(design_rows), 2, 5), dtype=bool)
        for i, pair in enumerate(design_rows):
            for arm, (m, y, _) in enumerate(pair):
                unique, = functions[(functions & m) == y]
                expected[i, arm] = (unique >> query[i]) & 1
        assert (expected[:, 0] != expected[:, 1]).all()
        both = fitted[sl].all(axis=1)
        keep = both[..., -1]
        assert keep.sum() == report["both_fit"]
        target = expected[:, :, None, :, None]
        five = (answers[sl] == target).all(axis=(1, 3)) & keep[..., None]
        joint = five & both
        assert five.any(axis=-1).sum() == report["ever_five"]
        assert joint.any(axis=-1).sum() == report["ever_joint"]
        assert joint[..., -1].sum() == report["final_joint"]
        active = joint[..., :-1]
        loss = active & ~five[..., 1:]
        alarm = active & ~(forecast[sl] == target).all(axis=(1, 3))
        assert active.sum() == report["next_from_joint"]
        assert loss.sum() == report["lost_five"]
        assert (loss & both[..., 1:]).sum() == report["lost_five_still_fit"]
        assert (loss & alarm).sum() == report["loss_hit"]
        assert (alarm & ~loss).sum() == report["loss_false_alarm"]
        panel = [r for r in steps if r["family"] == family]
        assert [int(r["step"]) for r in panel] == list(range(1, 97))
        for column, matrix in [("joint", joint), ("correct_five", five), ("both_now", both & keep[..., None])]:
            assert np.array_equal(matrix[..., 1:].sum((0, 1)), [int(r[column]) for r in panel])
        seen = [(int(r["group"]), int(r["seed"])-101, int(r["first"]), int(r["last"]), int(r["joint_steps"]))
                for r in visits if r["family"] == family]
        assert seen == [(i, j, t[0], t[-1], len(t)) for i, j in np.argwhere(joint.any(-1))
                        for t in [np.flatnonzero(joint[i, j])]]
        cases = [r for r in departures if r["family"] == family]
        assert len(cases) == 10 * loss.sum()
        checked = set()
        for r in cases:
            i, j, t = int(r["group"]), int(r["seed"])-101, int(r["step"])
            arm = 1-int(r["label"])
            k, = np.flatnonzero(query[i] == int(r["query"], 2))
            assert loss[i, j, t]
            checked.add((i, j, t, arm, k))
            index = (start+i, arm, j, k, t)
            for col, values in [("before", before), ("after", answers[..., 1:]), ("forecast", forecast)]:
                assert (float(r[col]) > 0) == values[index]
        assert len(checked) == len(cases)
        print(f"{family}: {keep.sum()} paired fits, {len(seen)} joint visits by distinct pairs, "
              f"{joint[..., -1].sum()} final hits, {(loss & alarm).sum()}/{loss.sum()} exits flagged"
              if loss.any() else f"{family}: {keep.sum()} paired fits, {len(seen)} pairs ever jointly correct")
        start = stop
    assert start == len(answers) and len(steps) == 192
    print(f"All {tables.size:,} final tables matched. Supplement checks passed.")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O to enable the checks.")
    verify()

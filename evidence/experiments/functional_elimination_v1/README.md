# One label selects five unseen answers

A small binary network makes it possible to count every function that fits a
data set. We compare that count with the outcomes of weight optimization from
paired random starts.

## What changes when the ninth label changes?

For the example below, all three arms start with the same eight labeled inputs.
They leave exactly two functions, A and B. On the ninth question 0000 both say
1. On 0001 they disagree. The five queries in the last column never enter the
training loss. Their order is 0010, 0100, 0101, 1000, 1010.

| Ninth example | Compatible functions | Exact fits / 1,024 | Five answers among exact fits |
|---|---|---:|---|
| 0000 → 1 | A and B | 981 | 414 gave 00000 and 567 gave 11111 |
| 0001 → 1 | A | 949 | All 949 gave 00000 |
| 0001 → 0 | B | 852 | All 852 gave 11111 |

Each informative arm found 48 distinct weight vectors among its exact fits.
In 790 of 1,024 paired starts both networks fit all nine training labels.
All 790 switched the five predictions in the required direction. The remaining
234 pairs missed at least one training label. The optimizer sees the common
eight examples and the ninth together from the start in each arm.

## Counting possible functions

Every four-bit input is encoded using −1 and +1. Each of three sign units takes
four weights and a bias. A sign output takes three weights and no bias.
All 18 parameters are ±1. Both sums have odd length so ties are impossible.
Each of the 262,144 weight assignments gives a 16-bit truth table. Deduplicating
the tables gives 2,112 functions.

| Added example | Remaining functions |
|---|---:|
| None | 2,112 |
| 0110 → 0 | 1,056 |
| 0111 → 1 | 446 |
| 1001 → 1 | 223 |
| 1011 → 0 | 54 |
| 1100 → 1 | 27 |
| 1101 → 0 | 7 |
| 1110 → 0 | 3 |
| 1111 → 0 | 2 |

This order describes intersections of constraints. An optimizer can move in
and out of agreement with individual observations during training.

## Replication across different sets of eight observations

We enumerated all choices of eight inputs and grouped reachable functions by
their labels on those inputs. Exactly 504,000 labeled sets left two functions.
Of these, 5,760 pairs disagreed on two queries, 331,200 on four, and 167,040
on six. The experiment targets the last group, where one distinguishing
label determines the other five. Its results are conditional on this choice.

We sampled 256 sets uniformly without replacement from that group, excluding
the example above. For each set we sampled one of the two unseen agreement
queries and one of the six disagreement queries. A denotes the function
answering 1 on the disagreement query. The five other answers vary by set.

| Outcome | Result |
|---|---:|
| Paired starts per configuration | 32 |
| Paired starts across 256 configurations | 8,192 |
| Redundant arm fit all nine | 7,906 |
| Redundant exact fits choosing A / B | 3,978 / 3,928 |
| Configurations with both solutions found in the redundant arm | 256 / 256 |
| Key label 1 fit all nine | 6,886 |
| Key label 0 fit all nine | 7,056 |
| Both key arms fit all nine | 5,922 / 8,192 (72.29%) |
| Five correct switches given both fits | 5,922 / 5,922 |
| Five correct switches across all starts | 5,989 / 8,192 (73.11%) |

Both key arms achieved a joint fit at least once on every configuration.
In 67 additional pairs all five unseen answers matched the two specified
functions even though at least one training answer was wrong. Scoring the
direction matters. Flipping all five irrespective of direction occurred
5,995 times.

The conditional five-answer result follows from the exhaustive count. The
empirical questions are how often optimization finds exact fits and whether
it actually reaches both functions when the data permit both. The result
depends on this architecture's finite set of reachable functions.

## Reproduce

Run from the evidence directory with NumPy and Python 3.10 or later.

```powershell
python -B experiments/functional_elimination_v1/experiment.py
```

[Code](experiment.py) · [Counts and tasks](../../records/functional_elimination_v1/results.json) ·
[Example weights](../../records/functional_elimination_v1/example.npz) ·
[Sample weights](../../records/functional_elimination_v1/sample.npz)

The CPU optimizer uses simulated annealing on the number of wrong training
answers. It flips one random weight at a time, accepting every non-increasing
move and an increase of k errors with probability exp(−k/T). Temperature
falls geometrically from 1 to 0.08 every 256 proposals and then resets.
Stop at the first exact fit or keep the earliest best state after 2,048
proposals. All three arms share initial weights, proposed indices and
uniform draws within each triplet. Seeds are 301 for task selection and
101 for the paired training stream.

The training routine receives nine examples only. It packs a hidden unit's
nine responses into bits to speed up weight updates. A separate direct
forward pass on the saved binary weights recomputes the 16 answers and
checks training errors, agreement with the function census and held outcomes.
Each NPZ records group × start × arm arrays for errors, best step, predictions
and weights (last axis of 18 signs). Input 0000 is the least significant bit
in each prediction word. The JSON task records contain the common input
mask, A and B truth tables, redundant input and distinguishing input.

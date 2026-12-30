# Which unseen answers are fixed before training?

Six observations left exactly 20 functions compatible with each data set in
this comparison. In one arm, all 20 functions agreed on four unseen queries.
After replacing two observations, the same number of functions survived and
none of the ten unseen queries had a unique answer. We recorded these
predictions before optimization. Across 480 paired data sets, all 122,880
training runs fit the six observations. Every forced answer was recovered,
and every query admitting two answers exhibited both across 128 starts.

[First pair](../../records/target_determination_v1/comparison.png) ·
[Before training](../../records/target_determination_v1/before.csv) ·
[Observed answers](../../records/target_determination_v1/after.csv) ·
[Counts](../../records/target_determination_v1/results.json)

## Exact census

We reuse the [4–3–1 sign network](../functional_elimination_v1/README.md).
Its 262,144 binary parameter assignments implement 2,112 distinct truth
tables on 16 inputs. Given a training set D, group tables by equality on D.
For a nonempty group V, an unseen query q is determined if all members of V
give the same bit on q. The group size alone cannot specify this property.

We enumerated all input subsets of size 0 through 10, considering every
realizable labeling. With up to five observations no unseen answer was
forced. With six through nine observations, 20 was the largest group that
forced at least one unseen answer. With ten it was 16. With at least eleven,
forcing another answer leaves at most four free bits, hence at most 16 tables.
This gives an exact maximum of 20 for this architecture.

Of the 46,560 six-example data sets leaving 20 functions, 480 forced four
unseen answers and 46,080 forced none. The 480 comprise 16 different input
sets with 30 labelings each. Every such input set consists of a four-bit
vertex, its four one-bit neighbors and its opposite vertex. On each of the
other six unseen queries exactly ten of the 20 functions give each answer.

## Matched intervention

Each of the 480 four-answer cases receives one distinct control sampled
without replacement from eligible zero-answer cases (seed 302). We keep
four labeled examples, six examples in total, identical counts of zero and
one labels and the same four queries outside training. Different inputs
replace the two other observations. All 480 pairs have 20 compatible
functions in each arm. The number of compatible weight assignments differs,
2,496 in the first arm, 1,728 in 139 controls and 1,776 in 341 controls.

For pair 0 both arms observe 0001, 0100, 1000 and 1111 with label 0.
The first arm also sees 0000 → 1 and 0010 → 0. The control instead sees
0101 → 1 and 1001 → 0. For the unseen input 0111, the first arm yielded
128 zeros. In the control 84 networks returned zero and 44 returned one.

## Training outcomes

| Quantity | Four forced | Matched control |
|---|---:|---:|
| Fits with zero training errors | 61,440 / 61,440 | 61,440 / 61,440 |
| Shared target queries exhibiting both answers | 0 / 1,920 | 1,920 / 1,920 |
| All open queries exhibiting both answers | 2,880 / 2,880 | 4,800 / 4,800 |
| Distinct functions per data set, min / median / max | 17 / 20 / 20 | 16 / 20 / 20 |

Each query count refers to a data set and a query together. There are 16
distinct input strings. The 1,920 forced answers include 960 zeros and
960 ones. All 245,760 corresponding predictions matched the census.
Agreement on forced queries follows from exact training fit. Both answers
being reached on every open query is an empirical result about the optimizer.
The observations specify no external truth on open queries. Agreement is
relative to the chosen function class and does not measure external accuracy.

## Replay

Run in order from the evidence directory with NumPy and Matplotlib.

~~~powershell
python -B experiments/target_determination_v1/prepare.py
python -B experiments/target_determination_v1/run.py
python -B experiments/target_determination_v1/figure.py
~~~

The first step writes the paired tasks, the per-query census and a plan with
file digests. The second checks those digests and reuses the original
bit-flip optimizer (seed 102, up to 2,048 proposals). Within each pair the
initial weights and proposal streams match. Only six inputs and labels enter
each training run. Direct forward passes on the final binary weights supply
all scores. The third step displays the first pair in generation order.
Raw weights and predictions are in [fits.npz](../../records/target_determination_v1/fits.npz).
Arms 0 and 1 denote the four-answer case and its control respectively.

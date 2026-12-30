# Is the order of two lookups learned from distinguishing examples?

The input is a list of two permutations on eight symbols, followed by a query q.
The first eight entries specify f, and the next eight specify g. Each model sees
the same 17 raw symbols and predicts one symbol. The two possible targets are
F = g(f(q)) and R = f(g(q)). Only the final answer is supervised.

[Result tables](../../records/indirect_composition_v2/REPORT.md) ·
[Figure](../../records/indirect_composition_v2/constraint_sweep.png) ·
[Original experiment](../indirect_composition_v1/README.md)

## Results for initialization 101

Each entry counts unseen questions answered correctly by both separately trained
versions, out of 8,960. At 0% the labels coincide and this measure is zero by design.

| Distinguishing rows | Dynamic attention | Position only | MLP | Reach2 |
|---:|---:|---:|---:|---:|
| 1,792 | 8,946 | 2,599 | 1,069 | 125 |
| 7,168 | 8,906 | 6,666 | 4,033 | 443 |
| 28,672 | 8,960 | 8,958 | 8,686 | 3,549 |
| 114,688 | 8,960 | 8,958 | 8,954 | 6,656 |

At 1,792 distinguishing rows the two position-only predictors missed a single
training answer between them. Dynamic routing gained 6,347 paired successes
on new tables. At 28,672 distinguishing rows that gain fell to two.
The MLP also came within six questions of dynamic attention at the highest
fraction. Reach2 showed a different pattern. Even at the highest fraction,
it fit 77.69% of the forward training answers and 100% of the reverse answers.
Its forward accuracy on new tables was still rising from 58.92% at epoch 32
to 74.29% at epoch 48. This budget leaves its limiting accuracy open.

## Intervention

| Fraction with F different from R | Distinguishing rows | Ambiguous rows |
|---:|---:|---:|
| 0% | 0 | 114,688 |
| 1.5625% | 1,792 | 112,896 |
| 6.25% | 7,168 | 107,520 |
| 25% | 28,672 | 86,016 |
| 100% | 114,688 | 0 |

The two pools come from the earlier experiment. We verify the saved arrays against the
original generator. Divide each pool into 64 equal parts balanced over the allowed
(query, F, R) triples. Each increase replaces additional ambiguous rows with distinguishing
rows. Previous distinguishing examples stay in the pool, and the original full ordering
is restored at 100%. Within a fraction, all architectures and both labels use exactly
the same rows and minibatch indices. The total input histogram, query counts and
answer counts match exactly. Changing the fraction also changes which table pairs
are present. It directly controls disagreement between these two candidate rules,
not uniqueness among every possible function.

At a positive fraction, fit two models from identical initial weights per architecture,
changing only the targets on distinguishing rows. On each held conflict input, success
requires both the F-trained and R-trained versions to give their respective answers.
The 0% condition has just one predictor per architecture and its paired success is
necessarily zero. Report its preference separately. Also test on unseen agreement
inputs. Each test set has 8,960 questions. Neither table has appeared at training
time in either role.

## Architecture control

The dynamic Transformer and the position-only Transformer share the same initial
weights, two blocks, width 80, four heads, feedforward width 264, learned positions,
pre-normalization, values, residuals and readout. Both have 140,456 parameters.
For dynamic attention the query, key and value projections use the normalized current
hidden sequence. The control applies the same query and key projections to normalized
learned positions alone at both layers. Values still use the normalized current sequence.
The weight matrix can change during training but is identical across inputs at any given
checkpoint. The position-only computation is checked against PyTorch multi-head
attention with explicit position queries and keys. The two paths use different arithmetic
kernels to avoid replicating the common score matrix. This test concerns content-based
routing. The position-only control retains learned mixing and softmax.

The other two comparisons use the original flattened MLP and the no-address
Reach2 token backbone. Reach2 executes five of its twelve layers on this input length.
The last symbol can receive information from every input. Its computation paths are
ordered and asymmetric. This design does not prescribe which algorithm a trained
model must use internally.

## Training and measurements

The prior 48-epoch training function is reused for all new fits. Adam, batch size 896,
6,144 updates, cosine learning rate 0.001 to 0.0001, no dropout or weight decay,
BF16 training and FP32 evaluation. Seeds are 401 for the tables, 939 for assigning the
mixtures, 101 for initialization and 202 for shuffling. The nine unchanged MLP,
Reach2 and Transformer endpoints from the original run are reused and rechecked.
No training extension enters the comparison. The other 27 fits are fresh.

At epochs 0, 4, 16, 32 and 48 the same functional response probe is used across
all cells. Its reference training panel is balanced over all off-diagonal triples.
It contains every distinguishing row of the 1.5625% mixture and equals the
distinguishing subset at 6.25%. Above that it is a subset. The panel is used as a
hypothetical intervention even at 0%. Its gradients never enter training. The
[Paper 19 local calculation](https://github.com/wind342/functional-reachability-papers/blob/papers/papers/19_The_Ordered_Functional_Operator.pdf)
uses an identity metric and zero optimizer memory. It measures local alignment
between a change in the training labels and the corresponding unseen logit margin.
Final scores come from the last epoch. No checkpoint or seed selection is performed.

## Reproduce

Use the Python environment with CUDA PyTorch, NumPy and Matplotlib. First reproduce
the original experiment if its local outputs are absent. Only its main run is needed.
Run the following from the evidence directory.

~~~powershell
python -B -u experiments/indirect_composition_v2/sweep.py
python -B -u experiments/indirect_composition_v2/evaluate.py
python -B -u experiments/indirect_composition_v2/summarize.py
~~~

The sweep skips complete cells. Checkpoint replay checks all training counts and
both held prediction arrays. Raw weights and generated files are stored in
output/indirect_composition_v2. The earlier endpoints stay in their original directory.

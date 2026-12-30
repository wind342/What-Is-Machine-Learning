# Two next-token architectures can implement the same complete rule

Reach2 and the Transformer returned the same correct 16-symbol string on **all 65,536 prompts** of language B for seeds 101 and 202 after 5,000 updates on 16,384 examples. Each paired comparison covers 1,048,576 generated symbols. The unique Boolean polynomials matched at every output position. In each model they reduce to 16 comparisons with the predecessor on the hidden cycle, with 32 linear terms in total over GF(2).

The first answer symbol illustrates the difference between the two languages. In A it equals 1 exactly when input symbols 1 and 9 differ. In B it equals 1 exactly when input symbols 1 and 11 differ. In the smaller training condition, Reach2 switched all 61,436 unseen complete answers on which the laws disagree in each of three paired starts. No training answer string was a correct full answer on an unseen input.

[All matched results](reach2/matched.csv) · [Stage means](reach2/summary.csv) · [Rule switches](reach2/common.csv) · [Shared equations](reach2/shared_equations.csv)

## Whole-domain accuracy

A pass requires all 16 greedy symbols correct at every prompt, including training prompts. Each row combines three seeds and two rules. Test means give equal weight to the six evaluations and count a string only when every symbol is correct.

| Training prompts | Updates | Reach2 passes | Transformer passes | Reach2 mean test | Transformer mean test |
|---:|---:|---:|---:|---:|---:|
| 4,096 | 5,000 | 6/6 | 0/6 | 100% | 55.20% |
| 16,384 | 5,000 | 6/6 | 2/6 | 100% | 34.09% |
| 16,384 | 15,000 | 6/6 | 2/6 | 100% | 71.73% |

The continued row uses the same six fits as the expanded row at a later point. Transformer seed 101, language A, missed just 16 of the 49,152 held-out answers at the end. Seed 303 in the same language answered 6,048 correctly. The all-or-nothing count and the mean describe different features of this spread.

## Shuffled control

With 4,096 examples, the three Reach2 models memorised 3,798, 3,716 and 3,789 complete training answers after shuffling. All three scored 0/61,440 on unseen complete strings. The corresponding Transformer fits memorised 52, 16 and 32 answers and also scored zero. The shuffle preserves full answer counts and the equality of answers on complementary prompt pairs. Neither architecture completely fit the shuffled data. The nearest-example baseline fit every training example and had zero correct complete test strings.

The controlled change in the pairing changes which law is realised. The comparison also shows that the common data and training budget can make exact recovery much more consistent in one architecture. This finding concerns these two implementations, this pair of rules and this budget. It does not establish a general ranking across tasks.

## Matched comparison

The two architectures receive the same training rows, targets, separator, causal next-token objective, order of minibatches, schedules and evaluation code. The Transformer results come from the original experiment at commit `726d42ae`. Both models predict the next symbol from a 16-bit prompt and the answer prefix. Starting with the prompt and separator alone, they append their own highest-scoring token 16 times. All 16 symbols must match. A generated separator counts as an error. The [original design](README.md) describes the hidden cycle, the complement pairing and the exact split.

We use the [Reach2 implementation](../ode1_reach2_v1/reach2.py) of the [Paper 25 comparison](../indirect_composition_v1/models.py). Its projections P and H, two fixed separators, residual update, tied readout and implicit positions are unchanged. There is no addressing head. Width was selected before training to approximate the Transformer's participating parameter count. A 17–32 token prefix activates distances 1, 2, 4, 8 and 16. The other seven cells are never called. At width 160 this gives 384,483 participating parameters out of 922,083 stored. The two-block Transformer at width 128 uses 395,008 parameters. It has its own sinusoidal positions and untied readout. Step counts are equal. Computational cost and initial weights differ between architectures.

The first two stages start independently from seeds 101, 202 and 303. For each architecture and seed, both laws start with identical weights. The smaller split also pairs the same complete answers at random among complement pairs. Training uses AdamW and 128 rows per batch. At 5,000 updates the continuation restores every expanded checkpoint, restarts AdamW and makes 10,000 more updates with the same examples. A checkpoint and its continuation belong to one trajectory.

## How to read the formula comparison

We compare the archived and new decision tables element by element. For every binary output, the [analysis](analyse.py) computes all coefficients of its multilinear polynomial over GF(2) and inverts the transform. The [shared equations](reach2/shared_equations.csv) list only coordinates that both models compute correctly on all 65,536 inputs for the same rule, stage and seed. Each row gives the one-based output position and two one-based input positions. The operator is XOR. A single error disqualifies that coordinate. The two tables can agree on an incorrect answer, so the [matched records](reach2/matched.csv) distinguish identical strings from correct coordinates. A shared equation establishes equality of the greedy decisions on this domain. Different internal computations can implement it.

## Reproduction

Run from the evidence directory. Use fresh output directories and the GPU Python environment from the [original study](README.md). For the cross-check, generate the three Transformer runs first with a common path stem and suffixes `_expanded` and `_continued`, as in the original local workspace.

```powershell
$study = 'experiments/next_token_law_v1'
$t = 'output/replay_transformer'
$r = 'output/replay_reach2'
python -B "$study/run.py" --out $t
python -B "$study/run.py" --expand --out "${t}_expanded"
python -B "$study/run.py" --expand --resume "${t}_expanded" --out "${t}_continued"
python -B "$study/run.py" --architecture reach2 --out "$r/base"
python -B "$study/run.py" --architecture reach2 --expand --out "$r/expanded"
python -B "$study/run.py" --architecture reach2 --expand --resume "$r/expanded" --out "$r/continued"
foreach ($stage in 'base','expanded','continued') {
    python -B "$study/analyse.py" --out "$r/$stage"
}
python -B "$study/cross_architecture.py" $t $r
```

Per-question predictions are in [the archive](../../records/laws/). GPU checkpoints and loss samples are omitted. The saved CSVs contain every endpoint, including failed fits and the shuffled control.

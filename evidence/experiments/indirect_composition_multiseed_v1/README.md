# Sensitivity to initialization in the two-table experiment

This folder extends [the original sweep](../indirect_composition_v2/README.md) in Section 6 of *What Is Machine Learning?*. It retains the original 36 final checkpoints from initialization 101 and adds the same 36 conditions for each of 102 and 103. All three initializations enter every reported mean. All three use the original order of the input blocks, f followed by g and q.

## Results

Each entry in the first three numeric columns is the number of additional held questions solved jointly by dynamic attention relative to positional mixing, out of 8,960. The last two columns are in percentage points.

| Distinguishing rows | Seed 101 | Seed 102 | Seed 103 | Mean | Sample SD |
|---:|---:|---:|---:|---:|---:|
| 1,792 | 6,347 | 7,005 | 6,875 | 75.25 | 3.89 |
| 7,168 | 2,240 | 3,145 | 249 | 20.96 | 16.54 |
| 28,672 | 2 | 3 | 41 | 0.17 | 0.25 |
| 114,688 | 2 | 46 | 8 | 0.21 | 0.27 |

At 1,792 distinguishing rows, the positional model pairs missed 1, 29 and 2 out of 229,376 training labels. Their mean paired accuracy on new questions was 24.53%. At 7,168 rows the gap varied most, ranging from 2.78 to 35.10 points. At the two highest fractions dynamic and position-only mixing nearly tied. At full distinction Reach2 forward accuracy ranged from 45.19% to 74.29% across initializations, while its reverse accuracy averaged 99.98%.

Replaying all 108 checkpoints reproduced the logged training counts and both sets of saved predictions. PyTorch warned of possible extra synchronization across CUDA streams during training. No timing comparison is used for the result.

## Measurement

Each experiment supplies two permutations of eight symbols and a query. Forward and reverse training differ only in the requested final answer, g(f(q)) or f(g(q)). The same 114,688 rows appear in both directions within a condition. Exactly 0, 1,792, 7,168, 28,672 or 114,688 rows distinguish these answers. One model suffices at zero because all training labels then coincide. Each positive fraction uses two separately trained models. Four architectures and three initializations give 108 final checkpoints.

The model parameters start from a fresh initialization at every condition. The dynamic and position-only Transformers start from identical weights within each seed. The latter computes queries and keys from learned positions alone. Both still obtain their values from the current sequence. The original Reach2 and MLP implementations are unchanged. All runs use seed 401 for the tables, 939 for the mixtures and 202 for minibatch shuffling. Each run ends at epoch 48 after 6,144 fused Adam updates with 896 rows per batch. The learning rate follows the original cosine schedule from 0.001 to 0.0001.

For each seed, count a test question if both trained predictors answer it correctly. The denominator is 8,960 held questions where the orders disagree. At zero distinguishing rows the paired score is zero by construction. Figure 5 plots the four positive fractions. A separate set contains 8,960 held questions with equal answers. The same questions recur across seeds. Variation between runs therefore describes sensitivity to initialization on fixed data.

## Data files

- [Paired counts](paired.csv) gives the number jointly correct and each direction's hits. The training counts use the full 114,688 rows. The agreement column averages hits across directions. At level zero the two columns describe a single predictor.
- [Final checkpoints](checkpoints.csv) includes each model's final training hits, choices on conflict questions, agreement hits and the epoch 32 score for its own target. Level is the number of distinguishing blocks out of 64.
- [Summary](summary.csv) reports means, sample standard deviations and ranges across initializations as percentages. The dynamic minus position row gives percentage points. Differences are paired within initialization before computing these summaries.
- [Run settings](settings.json) records seeds, input hashes and initial state hashes. Each hash list follows the seed order.

## Reproduction

Use the original [input experiment](../indirect_composition_v1/README.md) and [sweep](../indirect_composition_v2/README.md) first if the local seed 101 artifacts are missing. The repeat script reads those artifacts and writes new runs to a separate [directory](../../records/indirect_composition_multiseed_v1/). It verifies the original inputs against their generator, checks the distinct initializations, and checks the two Transformer state dictionaries for equality within seed. The score script reloads all final checkpoints and checks predictions against the saved arrays and training logs.

~~~powershell
python -B -u experiments/indirect_composition_multiseed_v1/repeat.py
python -B -u experiments/indirect_composition_multiseed_v1/score.py
~~~

The scripts write results under output. The CSV and JSON files here are a snapshot of the measurements used for the paper. They allow regeneration of Figure 5 without a GPU.

# Can next-token training realise an exact law?

A causal Transformer trained by conditional next-token prediction generated all 16 symbols correctly for every one of the 65,536 prompts in two runs of language B at step 5,000 with 16,384 examples. All 49,152 held-out prompts and their full answers were absent as complete prompts and answers from training. This is an exact statement about the greedy input-output function on this domain. It leaves the neural implementation open.

[Same test across stages](common.csv) · [Initial scores](base/scores.csv) · [Expanded scores](expanded/scores.csv) · [Continuation](continued/scores.csv) · [Recovered coordinates](expanded/coordinates.csv)

## What the machine saw

Each record contains 16 binary symbols, a separator, then 16 binary symbols. The model sees those tokens in their ordinary order. The ring below appears only in the generator. In language A compare each input bit with its successor on the ring. In B compare it with its predecessor. Write 1 for a difference and 0 for equality at the original position. For example the first bit compares positions 1 and 9 in A, positions 1 and 11 in B.

    9 → 13 → 6 → 16 → 14 → 5 → 2 → 7 → 12 → 4 → 15 → 3 → 10 → 8 → 11 → 1 → 9

[Data construction](data.py) groups inputs under rotation around this ring and simultaneous complementation of every bit. Whole groups of size 32 enter training. All shorter orbits stay in the test set. Rotating the input permutes the two rules' answers into each other, so the complete answer histograms match exactly. Complementing the input preserves every answer. Each input symbol considered separately is independent of every single output symbol on the training set. Each output has just two possible prompts, which are complements. The held-out answers therefore never appear as complete training answers. There are four inputs where A and B agree, all held out.

The initial shuffle permutes full answers among complementary prompt pairs independently in each split. It preserves the prompt list, full answer counts, complement invariance and zero individual input-output covariances. It destroys the consistent pairing with the ring. The shuffled models fit little of their training set, so they cannot serve as perfect memorisers. The separate nearest-example control stores every training pair, breaking Hamming distance ties by lowest integer ID. It fits training exactly and can never return a new full answer. Position-specific suffix counts use the last 1, 4 or 8 available symbols, with global per-position majority on ties. All methods generate autonomously at evaluation.

## Training and scoring

[Training](run.py) imports the original Paper 02 GrokTransformer with two blocks, width 128, four attention heads and no dropout. Only the vocabulary and context size change. A standard causal mask permits parallel scoring during training. The loss is ordinary cross-entropy on the 16 answer tokens given the prompt and preceding true answer tokens. The separator at index 16 predicts the first answer token. No intermediate labels, pairing positions, comparator modules or auxiliary losses are supplied. For evaluation the entire prefix is reevaluated after appending each greedy decision. A predicted separator is counted as an error and remains in context.

Seeds 101, 202 and 303 match initial weights and row order across languages within each stage. AdamW uses beta values 0.9 and 0.98, weight decay 0.1 and batches of 128. Training uses BF16 autocast on an RTX 4060 Ti, evaluation uses ordinary PyTorch float32 execution. The initial budget is 5,000 updates with peak learning rate 0.001, ten-step warmup and cosine decay to one tenth during the last fifth. The expanded arm retrains from scratch with the same budget on a nested set of four times as many unique prompts. The final arm loads every expanded checkpoint and trains on unchanged data for another 10,000 steps, restarting AdamW with peak rate 0.0006 and a new permutation stream. These follow-ups were chosen after seeing the preceding results. We report the fixed endpoints, including failures. The continuation changes the optimiser state as well as the number of updates.

## Testing for a law

[Analysis](analyse.py) takes the model's complete greedy decision table and computes the unique multilinear polynomial over binary values for every output coordinate by the Boolean Möbius transform. All 65,536 possible monomials per coordinate are available. Applying the transform twice must recover the table exactly. Coordinates with any nonbinary prediction are marked invalid. No target values enter the transform. For the two exact B solutions the entire output has just 32 terms, two per coordinate, all linear over GF(2). For example, output 1 equals input 1 plus input 11 modulo two on the whole domain. Reversing the answer key gives only 4 correct strings on 49,152 held prompts, precisely the agreement cases.

The expansion describes the function as executed, including its feedback decisions. A network could implement the same decisions in many ways. The result establishes that next-token prediction can implement an exact relational law. It gives no guarantee of success on a new length, a different language or a particular large chatbot.

## Paired results

Whole answers correct on the same 49,152 held-out inputs. The last column counts prompts where the two rules disagree and both independently trained models give their own rule's answer. The denominator there is 49,148.

| Training examples | Updates | Seed | A | B | Both follow their own rule |
|---:|---:|---:|---:|---:|---:|
| 4,096 | 5,000 | 101 | 12,099 | 49,123 | 12,090 |
| 4,096 | 5,000 | 202 | 49,136 | 49,127 | 49,111 |
| 4,096 | 5,000 | 303 | 3,288 | 58 | 7 |
| 16,384 | 5,000 | 101 | 2,083 | 49,152 | 2,082 |
| 16,384 | 5,000 | 202 | 12 | 49,152 | 12 |
| 16,384 | 5,000 | 303 | 25 | 117 | 0 |
| 16,384 | 15,000 | 101 | 49,136 | 49,152 | 49,133 |
| 16,384 | 15,000 | 202 | 48,932 | 49,152 | 48,929 |
| 16,384 | 15,000 | 303 | 6,048 | 9,121 | 1,216 |

The three shuffled runs scored 0/61,440 on their own unseen answers, with 52, 16 and 32 complete training answers correct out of 4,096. On the expanded split the nearest-example control fit all 16,384 observations but had 0/49,152 exact held-out answers. The suffix baselines scored at most 2/49,152 in either language. See [base](base/controls.csv) and [expanded controls](expanded/controls.csv).

The observed input matrix with a constant column has binary rank 17 in both splits. Within the class of affine binary maps this leaves exactly one rule per language. In the actual Transformer family, fitting all observations can still leave alternative decisions. For example the initial B models at seeds 101 and 202 both fit every training answer and disagree on 70 held-out prompts. The expanded A model at seed 101 after continuation fits all training strings yet misses 16 new ones. Increasing data volume alone does not ensure arrival at a fixed update count. Across the two budgets the number of passes per example also differs.

## Reproduction

From the evidence directory, using the GPU Python environment, choose three unused output paths. The [decision tables](../../records/laws/) contain every prediction. The GPU checkpoints and loss logs are omitted.

    python -B experiments/next_token_law_v1/run.py --out output/base
    python -B experiments/next_token_law_v1/run.py --expand --out output/expanded
    python -B experiments/next_token_law_v1/run.py --expand --resume output/expanded --out output/continued
    python -B experiments/next_token_law_v1/analyse.py --out output/base
    python -B experiments/next_token_law_v1/analyse.py --out output/expanded
    python -B experiments/next_token_law_v1/analyse.py --out output/continued
    python -B experiments/next_token_law_v1/compare.py output/base output/expanded output/continued --dest output/paired_laws.csv

Each scores file counts entire answers except for columns marked tokens. The coordinate files count polynomial monomials and list the linear terms using one-based positions. The machine-readable ring in meta.json is zero-based. The complete first run including the shuffled arm and both follow-ups are preserved.

# What Is Machine Learning?

**Mian Wang** · Paper 25 of [Functional Reachability](https://github.com/wind342/functional-reachability-papers)

[Read the paper (PDF)](What_Is_Machine_Learning.pdf) · [Download the evidence (ZIP)](https://github.com/wind342/What-Is-Machine-Learning/releases/download/v1.0.0/What_Is_Machine_Learning_Evidence.zip) · [Browse the evidence](evidence/README.md) · [Checksums](SHA256SUMS.txt)

> Machine learning is the process by which experience constrains the functions an architecture can realize and optimization changes which function the machine computes.

## What follows from six observations?

Give three learners the same six labels. Withhold the answer at `1010`. In this example we can count every possible answer before training.

| Architecture | Compatible functions | Possible answers at `1010` | Answer among exact fits | Exact fits / starts |
|---|---:|---|---:|---:|
| Sign network | 9 | 0 | 0 | 32 / 32 |
| Binary PFH cell | 2 | 1 | 1 | 28 / 32 |
| Reach2 | 1,024 | 0 or 1 | 1 | 16 / 16 |

All sixteen Reach2 fits gave the same answer. Exactly half the compatible Reach2 functions give the other answer. [Inspect the eleven rows in Figure 4](evidence/records/figure4.csv) or [explore all 1,696 disagreements](evidence/experiments/constraint_transfer_v1/opposite.csv).

## What rule did the machine learn?

A separate experiment trained Reach2 and a Transformer to generate answers one symbol at a time. On language B, two pairs of runs produced identical correct strings for every one of the 65,536 prompts after 5,000 updates on 16,384 examples. Expanding their complete decision tables recovered the same sixteen equations. The [run table](evidence/experiments/next_token_law_v1/reach2/matched.csv) includes all starts, failures and shuffled controls. The [equations](evidence/experiments/next_token_law_v1/reach2/shared_equations.csv) give the two input positions for each recovered output bit.

## Check the results

From a clone with Python 3.10 or newer and NumPy installed, run

```sh
python -B evidence/verify.py
```

The check runs on CPU. The [evidence guide](evidence/README.md) maps every figure to the records and gives separate instructions for retraining. The standalone evidence archive contains the same evidence folder and omits the manuscript.

[Combined collection, pages 246–259](https://github.com/wind342/functional-reachability-papers/blob/b167785cd4e829078b96fdc5d767eed60aa757e6/Functional_Reachability_25_Papers.pdf) · [Reading edition at publication](https://github.com/wind342/functional-reachability-papers/blob/b167785cd4e829078b96fdc5d767eed60aa757e6/papers/25_What_Is_Machine_Learning.pdf)

# What Is Machine Learning?

**Mian Wang** · Paper 25 of [Functional Reachability](https://github.com/wind342/functional-reachability-papers)

[Read the paper (PDF)](What_Is_Machine_Learning.pdf) · [Download the evidence (ZIP)](https://github.com/wind342/What-Is-Machine-Learning/releases/download/v1.0.1/What_Is_Machine_Learning_Evidence.zip) · [Browse the evidence](evidence/README.md) · [Checksums](SHA256SUMS.txt) · [Cite](#citation)

> Machine learning is the process by which experience constrains the functions an architecture can realize and optimization changes which function the machine computes.

## What follows from six observations?

Give three learners the same six labels. Withhold the answer at `1010`. In this example we can count every possible answer before training.

![Figure 4. The six observed labels agree in every row. At 1010 all nine sign functions give zero and both binary PFH functions give one.](figures/opposite.png)

**Figure 4.** Each row is a complete function. The red column shows where the two families must disagree.

| Architecture | Compatible functions | Possible answers at `1010` | Answer among exact fits | Exact fits / starts |
|---|---:|---|---:|---:|
| Sign network | 9 | 0 | 0 | 32 / 32 |
| Binary PFH cell | 2 | 1 | 1 | 28 / 32 |
| Reach2 | 1,024 | 0 or 1 | 1 | 16 / 16 |

All sixteen Reach2 fits gave the same answer. Exactly half the compatible Reach2 functions give the other answer. [Inspect the eleven rows in Figure 4](evidence/records/figure4.csv) or [explore all 1,696 disagreements](evidence/experiments/constraint_transfer_v1/opposite.csv).

## What rule did the machine learn?

Reach2 and a Transformer generated answers one symbol at a time. With 16,384 examples and 5,000 updates, two pairs of runs on language B gave the correct string on **all 65,536 prompts**. Expanding the complete answer tables recovered the same sixteen equations.

![Figure 6. Three grids show which pairs of input bits determine each output. Reach2 changes partners between A and B. The two architectures agree on B.](figures/lawmap.png)

**Figure 6.** Each row gives one equation. Take the two input bits marked by the square and circle and add them modulo two. In the first row, changing the language from A to B changes Reach2’s rule from `x₁ ⊕ x₉` to `x₁ ⊕ x₁₁`. Changing the architecture on B preserves all sixteen equations.

[Run table with failures and shuffled controls](evidence/experiments/next_token_law_v1/reach2/matched.csv) · [Recovered equations](evidence/experiments/next_token_law_v1/reach2/shared_equations.csv)

## Follow-up · When does an unseen answer change?

[Paper 19’s ordered operator applied to Table 1](supplement/README.md) predicted the direction of **99.36%** of 5,913,600 single-step changes in scores on unseen inputs. In one pair, both runs still fitted all nine observations after update 23, yet two of five unseen distinctions disappeared. The operator identified both before that update.

## Follow-up · Can a path integral recover a single exception?

Two 16-bit tasks differ in **one answer bit out of 1,048,576**. We integrated the internal responses of two Reach2 models and two Transformers. The recovered equations reproduced **all 4,194,304 decisions**. In complemented inputs, all four equations share 54 terms rotated across the output positions. Only the changed task needs one additional term.

[Experiment and integration accuracy](supplement/rule30/README.md) · [Download the 1 KiB Python evaluator](supplement/rule30/Rule30_compact.zip) · [Frozen models](supplement/rule30/weights/)

## Check the results

From a clone with Python 3.10 or newer and NumPy installed, run

```sh
python -B evidence/verify.py
python -B supplement/verify.py
python -B supplement/rule30/verify.py
```

All three commands run on CPU. The first checks the manuscript evidence. The second checks the ordered operator. The third evaluates both Rule 30 equation formats on every input. The [evidence guide](evidence/README.md) maps every figure to the records and gives separate instructions for retraining. The v1.0.1 ZIP contains the evidence folder only. Both follow-ups are available in the [current repository](https://github.com/wind342/What-Is-Machine-Learning/tree/paper/supplement).

## Citation

[GitHub citation metadata](CITATION.cff) · [Reading edition v1.0.1](https://github.com/wind342/What-Is-Machine-Learning/releases/tag/v1.0.1)

```bibtex
@unpublished{wang2026what,
  author = {Wang, Mian},
  title  = {What Is Machine Learning?},
  year   = {2026},
  note   = {Paper 25 of Functional Reachability, reading edition v1.0.1},
  url    = {https://github.com/wind342/What-Is-Machine-Learning/blob/v1.0.1/What_Is_Machine_Learning.pdf}
}
```

[Combined collection, pages 246–259](https://github.com/wind342/functional-reachability-papers/blob/b65b2ddb7c7358ccba9df865d4edbc3b75988293/Functional_Reachability_25_Papers.pdf) · [Paper in the collection](https://github.com/wind342/functional-reachability-papers/blob/b65b2ddb7c7358ccba9df865d4edbc3b75988293/papers/25_What_Is_Machine_Learning.pdf)

## Licensing

[MIT](LICENSE) covers the original code. The manuscript and original figures are available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

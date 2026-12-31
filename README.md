# What Is Machine Learning?

**Mian Wang** · Paper 25 of [*What Is Machine Learning? From Functional Reachability to Scientific Discovery*](https://github.com/wind342/functional-reachability-papers)

[Collection on Zenodo (v3.0)](https://zenodo.org/records/25833388) · [Collection DOI 10.5281/zenodo.25833388](https://doi.org/10.5281/zenodo.25833388)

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

## Check the results

From a clone with Python 3.10 or newer and NumPy installed, run

```sh
python -B evidence/verify.py
python -B supplement/verify.py
```

Both commands run on CPU. The first checks the manuscript evidence. The second scores the follow-up records in this repository. The [evidence guide](evidence/README.md) maps every figure to the records and gives separate instructions for retraining. The v1.0.1 ZIP contains the evidence folder only. The follow-up is available in the [current repository](https://github.com/wind342/What-Is-Machine-Learning/tree/paper/supplement).

## Citation

[GitHub citation metadata](CITATION.cff) · [Reading edition v1.0.1](https://github.com/wind342/What-Is-Machine-Learning/releases/tag/v1.0.1)

```bibtex
@unpublished{wang2026what_paper25,
  author = {Wang, Mian},
  title  = {What Is Machine Learning?},
  year   = {2026},
  note   = {Standalone reading edition v1.0.1. Paper 25 of {What Is Machine Learning? From Functional Reachability to Scientific Discovery}},
  url    = {https://github.com/wind342/What-Is-Machine-Learning/blob/v1.0.1/What_Is_Machine_Learning.pdf}
}
```

### Collected edition

Mian Wang (2026). [*What Is Machine Learning? From Functional Reachability to Scientific Discovery*](https://zenodo.org/records/25833388). Zenodo, v3.0. [DOI 10.5281/zenodo.25833388](https://doi.org/10.5281/zenodo.25833388).

[Paper 25 in the collection](https://github.com/wind342/functional-reachability-papers/blob/papers/papers/25_What_Is_Machine_Learning.pdf) spans pages 254–267 of the [combined PDF](https://github.com/wind342/functional-reachability-papers/blob/papers/Functional_Reachability_25_Papers.pdf). The author’s retrospective note follows on page 268.

## Licensing

[MIT](LICENSE) covers the original code. The manuscript and original figures are available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

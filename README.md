# What Is Machine Learning? What Is Inference?

**Two papers by Mian Wang** · [Learning](What_Is_Machine_Learning.pdf) · [Inference](What_Is_Inference.pdf)

**Learning is subtraction.** An architecture supplies a family of functions. Observations rule out incompatible functions. Optimization selects the function the machine computes.

**Inference is function composition at fixed weights.** Context supplies information the question alone lacks. A chain of thought passes each intermediate result to the next call. Two machines can agree on every answer and still use different algorithms.

| Study | Reading copy | Evidence | CPU replay |
|---|---|---|---|
| 25 · Learning | [What Is Machine Learning?](What_Is_Machine_Learning.pdf) | [ZIP](https://github.com/wind342/What-Is-Machine-Learning/releases/download/v1.2.0/What_Is_Machine_Learning_Evidence.zip) · [Checksums](SHA256SUMS.txt) | [Guide](evidence/README.md) |
| 27 · Inference | [What Is Inference?](What_Is_Inference.pdf) | [ZIP](https://github.com/wind342/What-Is-Machine-Learning/releases/download/inference-v1.0.0/What_Is_Inference_Evidence.zip) · [Checksums](INFERENCE_SHA256SUMS.txt) | [Guide](inference/README.md) |

## Paper 27 · What Is Inference?

A supplied history can distinguish two otherwise identical questions. A draft passes a computed result to the next call. The [three experiments](inference/README.md) separate those roles.

- **Context.** With adjacent counts fixed, restoring coherent walks raises accuracy on unseen cycles from 20.60% to 89.82% in Reach2 and from 25.68% to 76.23% in a Transformer.
- **Composition.** For Rule 30, six direct sixteen-step predictors each score 0/1,024 on held starts. Six four-step predictors, each called four times, recover the sixteenth state on all 65,536 rings.
- **Algorithms.** Three Transformers give identical answers to all 2,304 two-table questions. Even after trying all 5,040 symbol renamings, no two readers can share a writer. [Two questions suffice to see why](inference/README.md#three-checks-worth-trying).

[Paper 27 release](https://github.com/wind342/What-Is-Machine-Learning/releases/tag/inference-v1.0.1) · [Training instructions](inference/RETRAIN.md) · [Cite both papers](#citation)

## Paper 25 · What Is Machine Learning?

**Mian Wang** · Paper 25 of [*What Is Machine Learning? From Functional Reachability to Scientific Discovery*](https://github.com/wind342/functional-reachability-papers)

[Archived collection, edition 8 (Zenodo v3.0)](https://zenodo.org/records/25833388) · [Collection DOI 10.5281/zenodo.25833388](https://doi.org/10.5281/zenodo.25833388)

[Read the paper (PDF)](What_Is_Machine_Learning.pdf) · [Download the evidence (ZIP)](https://github.com/wind342/What-Is-Machine-Learning/releases/download/v1.2.0/What_Is_Machine_Learning_Evidence.zip) · [Browse the evidence](evidence/README.md) · [Checksums](SHA256SUMS.txt) · [Cite](#citation)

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

## When does a dynamic read change what a network can compute?

With one nonlinear unit, a fixed read admits **230** of the 256 binary decision tables. A query-dependent read admits **238**. With two units both admit all 256. In the larger two-table networks, explicitly constructed uniform reads solved both orders on every archived input.

On WikiText-103, a single learned read reduced mean test bits per byte from **1.7665** (Reach2) to **1.5723** (Reach3). Reusing cached keys and values and recomputing them gave logits within 0.000027 on the checked continuation.

[Function certificates](evidence/transport/experiments/attention_family_v1/tables.csv) · [Reach3 results](evidence/transport/experiments/wikitext103_reach3_v1/endpoints.csv) · [Replay scope](evidence/transport/README.md)

## What rule did the machine learn?

Reach2 and a Transformer generated answers one symbol at a time. With 16,384 examples and 5,000 updates, two pairs of runs on language B gave the correct string on **all 65,536 prompts**. Expanding the complete answer tables recovered the same sixteen equations.

![Figure 6. Three grids show which pairs of input bits determine each output. Reach2 changes partners between A and B. The two architectures agree on B.](figures/lawmap.png)

**Figure 6.** Each row gives one equation. Take the two input bits marked by the square and circle and add them modulo two. In the first row, changing the language from A to B changes Reach2’s rule from `x₁ ⊕ x₉` to `x₁ ⊕ x₁₁`. Changing the architecture on B preserves all sixteen equations.

[Run table with failures and shuffled controls](evidence/experiments/next_token_law_v1/reach2/matched.csv) · [Recovered equations](evidence/experiments/next_token_law_v1/reach2/shared_equations.csv)

## Does the network use the comparison internally?

In language B the first answer says whether bits 1 and 11 differ. Before the model writes anything, we can keep the prompt fixed and reverse the interaction of those two bits at one hidden position. The four models below originally answered every prompt correctly.

| Model | Seed | First answers switched at the early site | At the later site |
|---|---:|---:|---:|
| Reach2 | 101 | 0 | 65,536 |
| Reach2 | 202 | 0 | 65,536 |
| Transformer | 101 | 0 | 65,536 |
| Transformer | 202 | 0 | 65,536 |

In Reach2 the two sites are the projection and the second nonlinearity of the fifth active cell. In the Transformer they are the first attention sublayer and the end of the first block. The second block still runs. For each of the 16,384 settings of the other bits, we recompute the interaction from the four corresponding hidden states.

[First-symbol records](evidence/internal/experiments/token_law_paths_v1/first_symbol.csv) · [Extracted equations](evidence/internal/experiments/token_law_paths_v1/equations.json) · [Replay instructions](evidence/internal/README.md)

## Follow-up · When does an unseen answer change?

[Paper 19’s ordered operator applied to Table 1](supplement/README.md) predicted the direction of **99.36%** of 5,913,600 single-step changes in scores on unseen inputs. In one pair, both runs still fitted all nine observations after update 23, yet two of five unseen distinctions disappeared. The operator identified both before that update.

## Check the results

From a clone with Python 3.10 or newer and NumPy installed, run

```sh
python -B evidence/verify.py
python -B supplement/verify.py
python -B inference/verify.py
```

All three commands run on CPU. The first checks Paper 25, the second checks its follow-up and the third checks Paper 27. The [evidence guide](evidence/README.md) maps every figure to the records and gives separate instructions for retraining. Each evidence ZIP contains its own folder and excludes the papers. The follow-up is available in the [current repository](https://github.com/wind342/What-Is-Machine-Learning/tree/paper/supplement).

## Citation

[GitHub citation metadata](CITATION.cff) · [Reading edition v1.2.2](https://github.com/wind342/What-Is-Machine-Learning/releases/tag/v1.2.2)

```bibtex
@unpublished{wang2026what_paper25,
  author = {Wang, Mian},
  title  = {What Is Machine Learning?},
  year   = {2026},
  note   = {Standalone reading edition v1.2.2. Paper 25 of {What Is Machine Learning? From Functional Reachability to Scientific Discovery}},
  url    = {https://github.com/wind342/What-Is-Machine-Learning/blob/v1.2.2/What_Is_Machine_Learning.pdf}
}
```

[Paper 27 reading edition](https://github.com/wind342/What-Is-Machine-Learning/releases/tag/inference-v1.0.1)

```bibtex
@unpublished{wang2027inference,
  author = {Wang, Mian},
  title  = {What Is Inference?},
  year   = {2027},
  note   = {Paper 27, reading copy v8, evidence v1.0.0},
  url    = {https://github.com/wind342/What-Is-Machine-Learning/blob/inference-v1.0.1/What_Is_Inference.pdf}
}
```

### Collected edition

The current GitHub collection is edition 12. The Zenodo record below preserves edition 8.

Mian Wang (2026). [*What Is Machine Learning? From Functional Reachability to Scientific Discovery*](https://zenodo.org/records/25833388). Zenodo, v3.0. [DOI 10.5281/zenodo.25833388](https://doi.org/10.5281/zenodo.25833388).

[Paper 25 in the collection](https://github.com/wind342/functional-reachability-papers/blob/papers/papers/25_What_Is_Machine_Learning.pdf) spans pages 254–270 of the [combined PDF](https://github.com/wind342/functional-reachability-papers/blob/papers/Functional_Reachability_25_Papers.pdf). The author’s retrospective note follows on page 271. [Paper 27](https://github.com/wind342/functional-reachability-papers/blob/papers/papers/27_What_Is_Inference.pdf) follows on pages 272–282.

## Licensing

[MIT](LICENSE) covers the original code. Both manuscripts and their original figures are available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

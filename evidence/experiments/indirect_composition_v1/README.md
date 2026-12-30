# Which composition does the training set specify?

An example has two previously unspecified permutations of eight symbols and a query. The raw input
is the list of eight outputs of f, the eight outputs of g, and q. In one training example
the first table is [1,7,4,0,5,2,6,3], the second is [2,0,4,7,6,5,1,3], and q is 6.
The forward label is 1 and the reverse label is 7. No intermediate value or order flag is passed.

- A uses only rows where both orders agree. Both compositions satisfy these labels.
- B uses rows where they disagree and supplies g(f(q)).
- C replaces B's labels with f(g(q)). The input rows, initialization within each model,
  and minibatch indices are identical to B.

For B and C the main paired count is the number of new conflict inputs for which both
separately trained predictors give their own answer. On A, report the full split of choices
on these inputs. A uses a different training population. Only B versus C isolates a label change.
Neither order is a privileged answer for A. A separate agreement set checks transfer outside the
B/C training condition. The permutation banks for training and testing are disjoint in either role.

The common training budget is 6,144 Adam updates on 114,688 distinct rows per cell.
Each trajectory uses one initialization. The [Reach2 source](../ode1_reach2_v1/reach2.py)
is checked against its recorded file hash. It has no address head or normalization layers.
Of twelve paired layers, five can run on seventeen tokens. The comparison matches
participating parameter counts. It does not isolate attention from the other differences
between the three architectures.

## Functional response

At five checkpoints, freeze the model and compute the gradient h of the mean
forward-minus-reverse logit on the conflict test set. Apply the
[Paper 19 cross block](https://github.com/wind342/functional-reachability-papers/blob/papers/papers/19_The_Ordered_Functional_Operator.pdf)
by taking its inner product with the two negative training gradients at that same state.
The comparison uses Q = I and zero optimizer memory. It gives two directional derivatives
under prospective label choices. Adam trains the models independently of the probe.
Probe labels never contribute to a training step or checkpoint selection.

## Recorded results

| Model | B on conflict | C on conflict | Both correct | B on agreement | C on agreement |
|---|---:|---:|---:|---:|---:|
| MLP | 100.00% | 99.93% | 8,954/8,960 | 94.77% | 93.05% |
| Reach2 | 74.29% | 100.00% | 6,656/8,960 | 68.93% | 98.47% |
| Transformer | 100.00% | 100.00% | 8,960/8,960 | 100.00% | 100.00% |

An explicit attention layer was unnecessary for near-perfect performance on these fixed-size
conflict inputs. The Transformer transferred to agreement inputs more reliably and reached
perfect conflict accuracy by the first post-training probe at 512 updates. The MLP used
less wall time per full run. The Reach2 forward model still missed 22.31% of its training
examples. A separate 6,144-update continuation raised its training accuracy to 98.03%
and conflict accuracy to 94.90%.

All three models fit A perfectly. On new conflict inputs Reach2 chose reverse on 99.27%,
the Transformer chose forward on 78.02%, and the MLP chose neither on 56.83%. These
are preferences from this initialization. A alone leaves the intended order unspecified.

At the final checkpoints, switching the virtual label from reverse to forward increased
the local forward-margin rate in all nine cells. The two rates had strictly opposite
signs in seven cells. Both rates were negative for the A-trained MLP and positive
for the C-trained Reach2. A relative change of direction does not ensure a sign reversal.
PyTorch warned about possible extra CUDA stream synchronization during graph capture.
All runs completed and the saved models reproduced the predictions on reload.

## Reproduce

Run from the evidence directory in a fresh output directory with Python, NumPy, and a
CUDA build of PyTorch supporting BF16 and fused Adam. The recorded run used
PyTorch 2.13.0+cu132 on an RTX 4060 Ti.

```shell
python -B experiments/indirect_composition_v1/run.py
python -B experiments/indirect_composition_v1/continue_fit.py
python -B experiments/indirect_composition_v1/report.py
```

The second command is an optional follow-up on the underfit Reach2 forward cell. It
restarts Adam on the same examples with a smaller learning rate. Report its results separately.
The last command checks the splits and replays the saved models against training counts
and every held prediction. Results are written under `output/indirect_composition_v1/`.
Training opens fresh log files exclusively to protect earlier runs.

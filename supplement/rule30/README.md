# Can a path integral recover a rule and its single exception?

Supplement to [What Is Machine Learning?](../../What_Is_Machine_Learning.pdf) · [Download the 1 KiB evaluator](Rule30_compact.zip) · [CPU verification](verify.py) · [Measurements](results.json)

Paper 25 asks what function training leaves in a next-token model. Here two architectures learn two nearly identical functions. Can the internal responses recover the one decision that distinguishes them? We adapt the line integral from the mirror experiment in Paper 20 of [Functional Reachability](https://github.com/wind342/functional-reachability-papers).

A 16-bit ring evolves through four simultaneous updates. Each cell takes its left neighbor XOR the OR of itself and its right neighbor (Rule 30). Task A predicts the fourth state from the initial one. Task B changes only the final output bit of the all-zero prompt, from 0 to 1. Both training sets cover every input. This measures recovery on the complete finite domain. Figure 6 in the paper studies a separate task with held-out prompts.

## Try the exception

Unpack the small ZIP and run the following command from its folder with Python 3.10 or later.

    python -B compact.py 0000000000000000

```text
reach2_A 0000000000000000
reach2_B 0000000000000001
transformer_A 0000000000000000
transformer_B 0000000000000001
```

Every other prompt gives the same output in all four cases.

## Models and observations

Each model sees the input, a separator and the answer prefix during training. It never sees intervening generations or a neighborhood rule. We used the [Reach2](../../evidence/experiments/ode1_reach2_v1/reach2.py) and [Transformer](../../evidence/experiments/grokking_relational_overlap_v1/model.py) implementations from Paper 25, seed 101 and the same shuffled orders, batches of 256, fused Adam, 32 warmup updates and a peak learning rate of 0.001. The [frozen arrays](weights/) record the first checked perfect fit for each case. Reach2 A reached it at epoch 4, Transformer A at 40 and both B models at 64. All arrays were checked byte for byte against the original tensor values.

## Results

**The global integral recovered all 4,194,304 decisions and all binary coefficients.** Reach2 used 12 interior nodes, Transformer 48. Neither path used an endpoint score correction. The table gives counts of wrong output symbols out of 1,048,576 per model. The relative score error is the norm of the logit error divided by the norm of the original logits for the final global quadrature.

| Frozen model | 12 nodes | 48 nodes | Relative score error | Analytic increments, wrong symbols | Compact replay, wrong prompts |
|---|---:|---:|---:|---:|---:|
| Reach2 A | 0 | — | 2.01% | 0 | 0 |
| Reach2 B | 0 | — | 2.91% | 0 | 0 |
| Transformer A | 1,766 | 0 | 4.00% | 0 | 0 |
| Transformer B | 6,063 | 0 | 5.15% | 0 | 0 |

At 12 nodes the Transformer sometimes generated a separator in an answer position (27 such tokens in A and 2,285 in B). In B the final bit on the zero prompt should be 1. Its generated-prefix scores for 0 and 1 were 1.358 and 0.631 at 12 nodes, then −0.686 and 2.195 at 48 nodes. The two rollouts had different earlier predictions on this prompt.

[Quadrature diagnostic](refine.py). After the 12-node run, we drew 128 failed nonzero prompts per Transformer with seed 101 and checked the zero prompt separately. In double precision all 256 sampled failures persisted at 12 nodes, and all were corrected at 48 and 192. This motivated the exhaustive 48-node run in the original FP32 precision. The diagnostic uses the analytic result to select failures. The full rerun takes every prompt independently and does not use the diagnostic's answers.

Exact choices can coexist with score errors. For example, the Transformer B 48-node scores had a 5.15% relative Euclidean error despite getting every answer right. Analytic increments reduced the maximum absolute score error across all four models to $3.70\times10^{-13}$ or less. The independent Walsh replay differed from the original by at most $3.63\times10^{-13}$. Floating-point equality fails for many individual scores.

## What was integrated?

At each output position let $F$ be the three logits of the frozen model, including the separator score. In the reference prefix $b$, every binary input and generated token is replaced by the midpoint of the 0 and 1 embeddings. The separator remains fixed. For the actual prefix embedding $x$, set $h=x-b$. The straight path gives

$$
F(x) = F(b) + \int_0^1 J_F(b+t h)\,h\,dt.
$$

[Global quadrature](path.py) propagates the directional derivative through the frozen layers at interior Gauss–Legendre nodes. It starts with 12 nodes as in Paper 20. The integration variable here moves token embeddings, whereas the mirror experiment varied drive amplitude. Each step appends the argmax of the reconstructed scores, even when the winner is the separator. No endpoint labels, direct endpoint scores or archived choices enter this computation.

**Layerwise analytic increments** apply the fundamental theorem separately to each operation in FP64. For a linear map the increment is $W\Delta x$. For tanh we integrate its derivative using the primitive at the two preactivations. For ReLU the integral is the signed length above zero. Products carry the cross term. Softmax uses changes in shifted exponentials and their sum. Layer normalization carries the change in the centered second moment and rationalizes the square-root difference. Each update transports a reference activation and a finite increment to the next layer.

This second calculation uses both ends of local activation intervals. It is an algebraic rewrite of the network during extraction. It recovers the net change without identifying each input's share of the global straight-path integral. Both calculations use the original weights during extraction.

## Independent equations

For each case, [compare.py](compare.py) first checks the native FP64 model against the regenerated targets. Each path's logits are compared with direct scores on its own prefixes and on the original rollout. Only at this stage do the [targets](data.py) and [archived coefficients](equations.npz) enter. A separator error prevents a binary expansion. [Results](results.json) count it as a wrong symbol.

We export the discrete decisions from the global numerical integrals and the continuous scores from the analytic increments.

* [equations.npz](equations.npz) holds multilinear binary coefficients obtained by a subset transform of the recovered decisions. [standalone.py](standalone.py) evaluates the monomials directly.
* The optional local Walsh spectra encode all three continuous scores at every generated position as sums of signed products. They occupy 96 MiB across four models. This is an exhaustive change of basis for the reachable greedy prefixes. It does not reconstruct responses to arbitrary forced prefixes.

[finalize.py](finalize.py) independently complements the inputs in each binary table, aligns all 16 outputs by cyclic rotation, takes the majority coefficient for each monomial, and keeps every residual. [compact.py](compact.py) and [compact.json](compact.json) together run with Python alone. No training data, weights, NumPy or GPU are needed to compute decisions. The first input character corresponds to bit zero of the integer mask.

All four independent global extractions produced the same 54 shared masks. Let $z_i=1\oplus x_i$. For a mask $m$, multiply the $z$ values at its selected indices, rotated by output index $j$ modulo 16. XOR the 54 products to obtain $A_j$. B adds one term at the last position only.

$$
B_{16}=A_{16}\oplus \prod_{i=1}^{16} z_i .
$$

This term fires only at the all-zero prompt. In original coordinates A and B have 1,952 and 67,244 nonzero coefficients. All 65,536 coefficients of the last polynomial change. The compact representation exploits rotation and complemented coordinates after integration. Exact recovery concerns the four-step endpoint function. An endpoint function alone need not identify which one-step update produced it.

## Replay

Run from this folder. The first command only needs the two compact files. The score option needs the local spectra.

    python -B compact.py 0000000000000000
    python -B standalone.py 0101101001101001

From this directory in a clone, run the CPU check with Python and NumPy. It verifies file digests and tests both equation representations against freshly generated targets. It does not require the training environment.

    python -B verify.py

To recompute internal responses, run these commands in the same folder with CUDA PyTorch and NumPy (tested with PyTorch 2.13.0+cu132 and NumPy 2.2.6). The [loader](path.py) reads only the numeric arrays in weights/. The score writer refuses to overwrite a previous run. Generated files go to output/. Use a fresh clone to repeat the procedure.

    python -B run.py --check
    python -B run.py --nodes 12 0
    python -B compare.py
    python -B refine.py
    python -B run.py --nodes 48 --cases transformer_B transformer_A
    python -B compare.py --update transformer_B transformer_A
    python -B finalize.py
    python -B standalone.py 0101101001101001 --scores

Compare output/results.json with [the recorded run](results.json). Numerical score errors can vary with hardware. The zero-error checks concern binary decisions and coefficients. The optional score command uses the newly generated Walsh spectra.

For a separate retraining run, execute the following commands. Training writes to output/training/ and does not replace the released arrays.

    python -B data.py
    python -B train.py

The check compares directional derivatives on two prefixes against automatic differentiation of the original FP64 models. The maximum absolute derivative difference was below $3\times 10^{-13}$. The subset and Walsh transforms were inverted and the compact equations evaluated on every prompt.

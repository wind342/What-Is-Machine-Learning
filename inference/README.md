# What Is Inference?

**Mian Wang · Paper 27 · Evidence 1.0.0**

[Reading copy](https://github.com/wind342/What-Is-Machine-Learning/blob/inference-v1.0.0/What_Is_Inference.pdf) · [Paper 25](https://github.com/wind342/What-Is-Machine-Learning/blob/paper/What_Is_Machine_Learning.pdf) · [GPU training instructions](RETRAIN.md)

Paper 25 asks which answers the observations determine. Paper 27 fixes the weights and changes the computation. A supplied history can distinguish two otherwise identical questions. A draft can pass a computed result to another call. Even complete agreement on the final answers can leave the intermediate algorithm open.

## Run the checks

From the repository root or the directory containing the extracted `inference` folder, run

```sh
python -B inference/verify.py
```

Use Python 3.10 or later and NumPy. The release was tested with Python 3.12 and NumPy 2.4.4. Add `--verbose` for individual measurements. The checks run locally on CPU without downloading data. They verify the [file manifest](SHA256SUMS.txt), regenerate task inputs, rescore saved predictions and interventions, and compare the figure data to the original measurements. A failed check returns a nonzero exit status.

The archive contains synthetic tasks, training code and discrete predictions. The [training guide](RETRAIN.md) explains how to produce fresh weights. CPU replay checks the recorded functions and decisions. Training times and optimizer histories come from the archived logs. The manuscript and model weights are separate from this archive.

## Three checks worth trying

1. **Remove the distinguishing information.** In [396 pairs of walks](experiments/implicit_context_v1/streams.py), the final five sites coincide and the next sites differ. None of the 42 fits given only that suffix solves both members of any pair. With all eleven sites, coherent training gives 89.82% next-site accuracy in Reach2 and 76.23% in the Transformer. The corresponding reshuffled scores are 20.60% and 25.68%. Each period receives equal weight. The extended training runs are a separate comparison.
2. **Reuse the same function.** The [Rule 30 results](experiments/rule30_composition_v1/results.csv) separate held starts from the full domain. Each direct sixteen-step predictor scores 0/1,024 on held starts. Each four-step predictor iterated four times scores 65,536/65,536 on the full ring domain, including the training starts. Six fits per comparison cover two architectures and three seeds. The code checks the maps at every input.
3. **Change the draft while keeping the question fixed.** Three Transformers answer all 2,304 questions correctly after final-answer training. For questions 115 and 167, reader 101 requires symbol 0 twice. Reader 102 requires 2 and 0. No fixed renaming translates the first pair into the second. [Exhaustive comparisons](experiments/scratchpad_nonuniqueness_v1/pairs.csv) try all 5,040 renamings and allow a new writer. The three pairs still disagree on 533, 684 and 688 questions. These are full-domain fits, with no held-out lookup claims.

## From a figure to its evidence

| Paper | Data and scores | Recalculation |
|---|---|---|
| Fig. 1, §3 | [Stream results](experiments/implicit_context_v1/results.csv) · [extended coverage](experiments/implicit_coverage_v1/scores.csv) | [Prefix and transition audit](experiments/implicit_context_v1/audit.py) · [coverage](experiments/implicit_coverage_v1/audit.py) |
| Fig. 2, Tables 1–2, §§4–5 | [78 complete maps](experiments/rule30_composition_v1/maps.npz) · [run records](experiments/rule30_composition_v1/runs.json) | [Rescore each horizon and budget](experiments/rule30_composition_v1/audit.py) |
| Fig. 3, §6 | Same maps, autonomous two-call training | [Boolean expansion, rotation and all iterates](experiments/rule30_composition_v1/inspect_law.py) |
| Fig. 4, §§3 and 7 | [Training with writing positions](experiments/context_scratch_v1/scores.csv) · [inference-only changes](experiments/inference_draft_v1/scores.csv) | [Interventions](experiments/context_scratch_v1/uses.py) · [frozen decoding](experiments/inference_draft_v1/audit.py) |
| Fig. 5, Table 3, §§8–9 | [Writers and forced answers](experiments/scratchpad_nonuniqueness_v1/decisions.npz) · [reader scores](experiments/scratchpad_nonuniqueness_v1/models.csv) | [All renamings and optimal readers](experiments/scratchpad_nonuniqueness_v1/verify.py) |

The [figure audit](manuscript/training_inference_v5/records.py) reads the individual studies. To redraw all five figures with Matplotlib, run `python -B inference/manuscript/training_inference_v5/plots.py` in a working copy. The [plotting values](manuscript/training_inference_v5/measurements.json) are also checked by the main command.

## Reading the records

Walk counts pool three seeds for paired questions. Each training stream has seventeen sites. The main prediction uses eleven sites to predict the twelfth. In the auxiliary six-period stress test the frozen draft archive stores packed correctness masks. Held walks retain the actual choices.

Rule 30 uses bit zero as the least significant bit. Map entry `x` is the whole ring after one model call on ring `x`. Arms A, B, C and D denote direct, autonomous, trajectory and first-step supervision. For Fig. 2 use `iterated_to_16`. For Table 1 use `held` at the requested horizon. Table 2 changes the training subset. The alternative half-turn update is constructed analytically.

For the two tables, index rows from zero. `joint_` models had explicit intermediate supervision. `adam_` and `free_` are successive checkpoints of the same three final-answer runs, before and after full-batch refinement. The [Adam](experiments/scratchpad_nonuniqueness_v1/training.csv) and [L-BFGS](experiments/scratchpad_nonuniqueness_v1/extension.csv) logs report their stopping points. Scores for the joint control use the recorded supervised checkpoints.

[Repository license](https://github.com/wind342/What-Is-Machine-Learning/blob/inference-v1.0.0/LICENSE) · [Paper 27 release](https://github.com/wind342/What-Is-Machine-Learning/releases/tag/inference-v1.0.0)

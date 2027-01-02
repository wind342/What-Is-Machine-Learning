# Evidence for What Is Machine Learning?

This package contains the experimental code, recorded predictions and result tables for the 17-page reading edition of Paper 25. The controlled tasks use binary functions or permutations. The language measurements use WikiText-103 raw v1. No external datasets or network requests are needed to score the records.

## Check the archived results on CPU

Run these commands from the directory containing this file. Use Python 3.10 or newer and NumPy. The release was checked with NumPy 2.4.4.

```sh
python -m pip install numpy
python -B verify.py
```

[verify.py](verify.py) first checks the [file digests](SHA256SUMS.txt). It evaluates saved sign weights, compares compatible functions, recounts matched answers and directed switches, scores the held permutation tasks and expands the recorded next-token outputs. It also checks the transport certificates, composition counts and per-seed language statistics. It never trains a model. The language replay uses recorded results and excludes the corpus and model weights. The finite-family scans and GPU predictions are inputs to this replay. Regenerating the scans or the capacity witnesses requires the experiment scripts below.

## Find a result

| Reading edition | Question | Protocol and records |
|---|---|---|
| Figures 1–2, pp. 3–4 | What does a ninth label decide? | [Enumeration and fitting](experiments/functional_elimination_v1/README.md) · [257 tasks and outcomes](records/functional_elimination_v1/results.json) |
| Figure 3, p. 5 | What changes with twenty surviving functions in each arm? | [Matched design](experiments/target_determination_v1/README.md) · [Before](records/target_determination_v1/before.csv) · [After](records/target_determination_v1/after.csv) |
| Figure 4, p. 6 and Table 1, p. 10 | Does an implication transfer across architectures? | [Protocol](experiments/constraint_transfer_v1/README.md) · [Complete census](records/constraint_transfer_v1/census.json) · [Fit counts](records/constraint_transfer_v1/results.json) · [Capacity](records/constraint_transfer_v1/capacity.csv) |
| Figure 5, pp. 7–8 | How does the attention advantage change with distinguishing examples? | [Three initializations](experiments/indirect_composition_multiseed_v1/README.md) · [Paired counts](experiments/indirect_composition_multiseed_v1/paired.csv) · [Predictions](records/indirect_composition_multiseed_v1/) |
| Section 6.4, p. 9 | Which functions does a dynamic read add? | [All 256 tables](transport/experiments/attention_family_v1/tables.csv) · [Uniform construction](transport/experiments/attention_family_v1/original.py) |
| Sections 6.5 and 7.3, pp. 9–10 | Which history does Reach3 read? | [Replay guide](transport/README.md) · [Per-seed results](transport/experiments/wikitext103_reach3_v1/endpoints.csv) · [Edits](transport/experiments/wikitext103_reach3_v1/interventions.csv) |
| Figure 6 and Table 2, pp. 11–12 | Which equations give the complete generated strings? | [Paired analysis](experiments/next_token_law_v1/REACH2.md) · [All 42 decision tables](records/laws/) · [Equations](experiments/next_token_law_v1/reach2/shared_equations.csv) |
| Sections 8.2–8.3 and Table 3, pp. 12–13 | Does the comparison enter the computation? | [Path integrals](internal/experiments/token_law_paths_v1/inspect_paths.py) · [First-symbol interventions](internal/experiments/token_law_paths_v1/first_symbol.csv) · [All sixteen outputs](internal/experiments/token_law_paths_v1/cuts.csv) |

## Check the internal response

The CPU verifier evaluates all eight sets of equations against the recorded strings and checks the intervention counts. To repeat the hidden-state interventions using the frozen networks, extract the [v1.2.0 release ZIP](https://github.com/wind342/What-Is-Machine-Learning/releases/download/v1.2.0/What_Is_Machine_Learning_Evidence.zip) and follow the [GPU instructions](internal/README.md). The Git checkout contains the code and small records.

The original ninth-label experiment used the example and a separate sample of 256 sets. Table 1 uses a new paired replay on all 257 sign sets and 128 PFH sets. The directed-switch denominator counts pairs in which both fits succeeded. In Figure 5, the 0.17 percentage point gap occurs at 25% distinguishing rows. The gap at 100% is 0.21 points.

## Read the arrays

Use `numpy.load(path, allow_pickle=False)`. In the four-bit experiment, the low bit of a packed function is its answer to 0000. The high bit is its answer to 1111. [Figure 4](records/figure4.csv) expands the functions for group 11.

For Figure 5, [queries.npz](records/indirect_composition_multiseed_v1/queries.npz) holds the two sets of 8,960 test inputs. Each seed archive contains the predictions of 36 trained models on both sets. Keys give the number of distinguishing blocks out of 64, model, training direction and test set. For example, `d16_transformer_forward_conflict` uses 16 distinguishing blocks. The zero condition shares one predictor between directions.

For Figure 6, each archive contains arrays indexed by language and seed, such as `B_101`. Each row is the generated 16-symbol string for the input whose least significant bit is the first input coordinate. The archives retain invalid tokens and unsuccessful runs. [data.py](experiments/next_token_law_v1/data.py) generates the exact train mask, targets and shuffled comparison. [analyse.py](experiments/next_token_law_v1/analyse.py) computes the unique multilinear polynomial on the binary cube. Coordinates in the equation CSV are one-based.

## Regenerate the experiments

Use a fresh copy and start in this directory. Reruns create a separate `output/` tree. Keep the archived files in `records/` unchanged. The GPU runs used an RTX 4060 Ti and PyTorch 2.13.0+cu132. Install CUDA-enabled PyTorch, NumPy and Matplotlib for the full workflow. The original seeds, budgets and splits are in each protocol. Hardware and library versions can affect optimization outcomes.

1. Follow [functional elimination](experiments/functional_elimination_v1/README.md), then [target determination](experiments/target_determination_v1/README.md). Both use CPU.
2. Run the [cross-architecture scripts](experiments/constraint_transfer_v1/README.md) in the listed order. [capacity.py](experiments/constraint_transfer_v1/capacity.py) constructs and tests all 65,536 four-bit function tables per seed. Those constructed weights never enter training.
3. Run the [permutation task](experiments/indirect_composition_v1/README.md), [sweep](experiments/indirect_composition_v2/README.md) and [three-seed extension](experiments/indirect_composition_multiseed_v1/README.md) in sequence. The optional extra training branch is excluded from Figure 5.
4. Use the commands in [the paired next-token study](experiments/next_token_law_v1/REACH2.md) for both architectures. For the per-stage Transformer polynomial tables, run [analyse.py](experiments/next_token_law_v1/analyse.py) once for each Transformer output folder as well.

This release includes the [Reach2 implementation](experiments/ode1_reach2_v1/reach2.py) and [Transformer implementation](experiments/grokking_relational_overlap_v1/model.py) used by the scripts. The study protocols refer to this directory as the working root. The release ZIP includes the twelve frozen next-token checkpoints under internal/output for the new interventions. Optimizer states and language corpus weights are omitted. The independent cost comparison in Section 7 is an analytic calculation. This archive contains no deployment cost measurements.

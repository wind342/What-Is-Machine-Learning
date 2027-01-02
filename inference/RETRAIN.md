# Regenerating model decisions

The published [CPU checks](README.md) use the archived decisions. For new training, use a **fresh directory** with just the Python files from `inference/experiments`. Several original trainers create CSV and NPZ files beside their code and refuse to replace existing files. The following command prepares an empty experiment tree from the repository root or from the parent of the extracted folder.

```sh
python -B -c "from pathlib import Path as P; import shutil; src=P('inference/experiments'); assert src.is_dir(); shutil.copytree(src,'paper27-run/experiments',ignore=shutil.ignore_patterns('*.npz','*.csv','*.json','*.md','__pycache__'))"
cd paper27-run
```

Use NumPy and a CUDA build of PyTorch on an NVIDIA GPU. The recorded runs used an RTX 4060 Ti and PyTorch 2.13.0+cu132. The scripts resolve paths relative to their own locations. Run the commands below in order. Each study writes checkpoints or logs under `output/`. Numeric kernels can change optimization outcomes. The assertions testing exact fits and the locations of specific solutions refer to the published runs. Keep fresh results separate when comparing them.

## Context and continuation

```sh
python -B experiments/implicit_context_v1/train.py
python -B experiments/implicit_context_v1/evaluate.py
python -B experiments/implicit_context_v1/audit.py --save
python -B experiments/implicit_coverage_v1/train_coverage.py --radius 2 --passes 3
python -B experiments/implicit_coverage_v1/train_coverage.py --radius 3
python -B experiments/implicit_coverage_v1/train_coverage.py --radius 3 --passes 3
python -B experiments/implicit_coverage_v1/train_coverage.py --radius 3 --arm B
python -B experiments/implicit_coverage_v1/audit.py --save
```

The first stage supervises all next sites. The second varies the training moves and schedule on the original split. See the [stream protocol](experiments/implicit_context_v1/PROTOCOL.md) and [coverage protocol](experiments/implicit_coverage_v1/PROTOCOL.md).

## Trained drafts and drafts added after training

```sh
python -B experiments/context_scratch_v1/fit.py
python -B experiments/context_scratch_v1/evaluate.py
python -B experiments/context_scratch_v1/audit.py --save
python -B experiments/context_scratch_v1/uses.py --save
python -B experiments/inference_draft_v1/run.py
python -B experiments/inference_draft_v1/audit.py --save
```

The [final-site experiment](experiments/context_scratch_v1/PROTOCOL.md) has its own fits. The [inference-only experiment](experiments/inference_draft_v1/PROTOCOL.md) loads both direct and full-stream checkpoints without updating them.

## Rule 30

```sh
python -B experiments/rule30_composition_v1/data.py
python -B experiments/rule30_composition_v1/train.py
python -B experiments/rule30_composition_v1/stress.py
python -B experiments/rule30_composition_v1/size.py
python -B experiments/rule30_composition_v1/check_cuda.py
python -B experiments/rule30_composition_v1/audit.py --pack
python -B experiments/rule30_composition_v1/inspect_law.py
```

The [protocol](experiments/rule30_composition_v1/PROTOCOL.md) defines the original comparison. The stress runs add seeds, longer schedules and matched label presentations. The size runs vary the number of starts. The CUDA check compares all saved maps with their native forward passes.

## Two-table composition

```sh
python -B experiments/scratchpad_composition_v1/train.py
python -B experiments/scratchpad_composition_v1/audit.py
python -B experiments/scratchpad_final_only_v1/train.py
python -B experiments/scratchpad_final_only_v1/train.py --resume output/scratchpad_final_only_v1 --out output/scratchpad_final_only_v1/continued
python -B experiments/scratchpad_nonuniqueness_v1/continue_fit.py
python -B experiments/scratchpad_nonuniqueness_v1/refine.py 101 102 103
python -B experiments/scratchpad_nonuniqueness_v1/collect.py
python -B experiments/scratchpad_nonuniqueness_v1/verify.py
```

Each of 24 permutations of the first table pairs with every permutation of the second table and each of four queries. The joint controls receive the first lookup result. The independent final-answer models optimize a sum over seven possible drafts and write greedily at evaluation. The continuation restarts Adam and balances final labels. The last stage runs full-batch L-BFGS with strong Wolfe search on the same objective. Collection checks the published exact checkpoints before computing forced responses.

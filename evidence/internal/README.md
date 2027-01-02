# Internal responses in next-token prediction

Run from the evidence/internal folder with Python 3.10 or later.

    python -B experiments/token_law_paths_v1/replay.py

This CPU check uses the standard library. It enumerates the inputs and compares
the equation outputs with the stored digests for the eight exact fits.

    python -B experiments/token_law_paths_v1/first_symbol.py

Use the [release ZIP](https://github.com/wind342/What-Is-Machine-Learning/releases/download/v1.2.0/What_Is_Machine_Learning_Evidence.zip) for this GPU check. Only the ZIP includes the frozen checkpoints. This repeats the four-model intervention table on CUDA with PyTorch and NumPy.
It verifies checkpoint hashes, coverage of the full domain, original decisions
and all counts in first_symbol.csv. Each quartet uses the two coordinates in
the recovered first equation. The operation changes only the final position
in a 17-token sequence. For Reach2 the early and late cuts are projection and
separator2 of the last active cell. For the Transformer they are attention1
and block1. The reverse_opposite column counts opposite binary decisions.

The output folders contain the twelve original checkpoints, greedy strings and
the two copies of the same prompt bank. For full recomputation, work in a
fresh extraction. Run the following scripts in experiments/token_law_paths_v1
in order with CUDA. The collection step rewrites derived summary files there.

    decode.py
    inspect_paths.py
    interaction.py
    single.py
    route.py
    collect.py

summary.csv reports all twelve checkpoints. responses.csv gives position
contributions. cuts.csv records the sixteen-output intervention. prefixes.csv,
single.csv and routes.csv document the separate history controls. precision.csv
records the three finite-precision disagreements against archived choices.
No training is required. GPU arithmetic can vary across environments.

# Direct prediction and repeated computation on Rule 30

The input is a 16-bit ring. The answer is the complete ring after k updates,
k in 2, 4, 8, 16. Only the data generator uses Rule 30. Use the original
Rule 30 Reach2 and Grok Transformer backbones. Every call sees 16 binary
input tokens and 16 identical query tokens and returns 16 simultaneous
binary decisions. This removes within-answer feedback from the old decoder.

* A learns start to endpoint for each k and is called once.
* B receives the same endpoint labels. It emits its own 16 binary symbols
  k times, with shared weights and no labels on earlier states. Use hard
  decisions in the forward pass with the straight-through sigmoid surrogate
  for backpropagation. This restricts the draft to the current ring and
  uses a biased gradient. No original prompt bypasses that bottleneck.
* C learns every adjacent transition on the taught trajectories with true
  preceding states in training. At test time it uses its own predictions.
* D learns only the first transition. Train it once and reuse that frozen
  function across all four horizons. C and D use the same state interface.

Use an independent seed 2701 to reserve 1,024 random starts. Reject training
trajectories touching ANY of those states at ANY offset through step 16.
Use 16,384 eligible starts. The main comparison gives each arm 16,384
labelled rows before deduplication. C uses the first 16,384/k starts and k
transitions each, which may include repeats. Count unique inputs separately.
A, B and D see the same start set. Repeat the comparison with C given all
starts if needed, explicitly accounting for its extra labels.

Per fit use 2,048 Adam updates of 256 calls per update (524,288 calls).
B uses 256/k starts per update, with k calls per example. Thus it sees fewer
loss terms per update. C batches its teacher-forced transitions in parallel.
A, C and D receive 32 passes, B receives 32/k passes. Match seeds and
initial parameters within an architecture. Seed 101 is the full grid.
Report training fit, held exact strings, bit agreement and all-state scores,
plus actual training time and calls at inference. Read the final weights,
never select by test performance. Track training on the same fixed subset.
Where possible reuse the entire predicted map to evaluate chains exactly.

# Same observations, different implications

Paper 25 follow-up to [one label](../functional_elimination_v1/README.md) and [twenty survivors](../target_determination_v1/README.md). Every input is a four-bit word. We ask what the compatible functions must answer before fitting and what independently trained predictors actually answer.

## A six-observation example

The first opposing case sampled for the GPU comparison is group 11 in [the full list](opposite.csv). All three learners receive the same six labels.

| Input | 0000 | 0001 | 0010 | 0011 | 0110 | 1101 | **1010** |
|---|---:|---:|---:|---:|---:|---:|---:|
| Given label | 1 | 0 | 1 | 1 | 0 | 1 | withheld |

| Family | Compatible functions | Possible answer at 1010 | Observed answer among exact fits | Exact fits / starts |
|---|---:|---|---|---:|
| Original sign network | 9 | 0 | 0 | 32/32 |
| Binary PFH cell | 2 | 1 | 1 | 28/32 |
| Continuous Reach2 | 1,024 | 0 and 1 | 1 | 16/16 |

The two small families force opposite answers. Reach2 can give either answer and chose 1 in every fit here. The experiment supplies no external truth for the withheld bit.

## Complete census

Of 512,512 possible six-label sets, 474,352 admit at least one exact fit in each small family. Across their 4,743,520 unseen set–query pairs, the two families force the same answer in 7,168 cases and opposite answers in **1,696**. Only the sign network forces the answer in 7,040 cases, only PFH in 1,106,176, and both leave it open in 3,621,440. The opposing cases concern 1,696 distinct sets. Excluding all PFH parameter assignments that tie anywhere retains every one of the 1,568 functions and all 1,696 conflicts.

Exactly **1,024** observation sets leave twenty functions in each family. Every unseen answer remains open in the sign family. In PFH, 128 sets fix none, 512 fix one, 256 fix two and 128 fix three. Across the 1,408 PFH-fixed questions, both networks fitted all 32 starts per set. PFH agreed throughout. The sign network exhibited both answers on 1,377 questions.

## Matched observations within each family

For each original panel use six labels, twenty distinct surviving functions and four fixed unseen answers. Replace two observations while keeping four labeled rows, class counts and the same four queries. Each control retains twenty functions and fixes zero unseen answers. On PFH, there were also 384 six-label sets fixing **five** answers with twenty survivors. The replication uses every four-answer case.

| Source of matched pairs | Pairs | Exact fits across both arms | Fixed bits predicted as required | Control questions exhibiting both answers |
|---|---:|---:|---:|---:|
| Sign | 480 | 122,880/122,880 | 245,760/245,760 | 1,920/1,920 |
| PFH | 384 | 98,304/98,304 | 196,608/196,608 | 1,485/1,536 |

Once all compatible functions agree, correctness conditional on exact fitting follows logically. The independent observations are fit rates, how often open answers vary, and which implications survive a change of family. In 51 open PFH controls 128 starts produced a single answer.

## One label and five other answers

For eight observed inputs, 167,040 sign sets and 9,600 PFH sets leave two functions that differ at six positions. Train with a redundant ninth label or either answer on a distinguishing input. Only that last pair enters the paired-fit column. A directed switch requires both resulting five-bit vectors to match the two predicted vectors in order.

| Source of cases | Learner | Both arms fit / paired starts | Directed five-answer switches among those fits |
|---|---|---:|---:|
| Sign, 257 cases | Sign | 5,974/8,224 | 5,974 |
| PFH, 128 cases | PFH | 946/4,096 | 946 |
| Sign, 257 cases | Reach2 | 4,077/4,112 | 0 |
| PFH, 128 cases | Reach2 | 2,037/2,048 | 4 |

The sign panel includes the original illustrative case and the 256 other sets. This replay uses 32 starts for each, with a new joint random stream. PFH reached both exact fits at least once for 122 of the 128 cases. On the sign panel Reach2 flipped all five bits in six paired fits, always in a different pattern from the predicted one. The source-family implication is specific to that family.

## Stable choice with open alternatives

Reach2 fitted every six-label case in both matched panels. On the sign panel it reproduced all **30,720/30,720** targeted bits across 480 sets and 16 starts. In the controls, 102 of 1,920 questions exhibited both answers. On the PFH panel it reproduced **23,675/24,576** bits and all four together in 5,243/6,144 fits. In the 128 sampled opposing sets it matched the PFH answer in 1,770 of 2,047 exact fits and the sign answer in 277. One fit failed. Eight questions exhibited both answers.

A separate capacity calculation checks the meaning of this stability. For the 16 inputs, let U contain the inputs to the third active cell's H at the answer position. Let w be the difference between tied embeddings 1 and 0 and b the logit gap at H=0. For any desired vector t of 16 signs, choose

    H = w [U⁺(t − b)]ᵀ / (wᵀw).

Then b + U Hᵀ w = t whenever U has row rank 16. All 16 separator seeds attained rank 16 with the first two H maps set to deterministic random matrices. We passed **every one of the 65,536 tables** through the original forward function for each seed. The smallest signed margin was 0.9997498. Six labels therefore leave exactly 1,024 possible tables, and nine leave 128. These constructed parameters serve only as capacity witnesses. Adam received none of them.

## Methods and replay

- [Census](census.py) uses the [original sign model](../functional_elimination_v1/experiment.py) and one original [CausalPairedPH](../ode1_reach2_v1/reach2.py) cell of width two. The first two signs are source and the last two current. P, H and the two-component output vote have 8, 4 and 2 binary signs. Two fixed separators use seed 101. The residual path is intact. A positive vote means 1. This discrete cell is a separate architecture from full Reach2. Changing the family changes capacity and parameterization together.
- [Plan](plan.py) reuses the original 480 pairs and the original switch inputs. It freezes the PFH matches, switches and GPU samples with RNG seed 302. [Design](design.csv) uses integer bit masks with row 0000 in the least significant bit. Groups within each panel are zero-based. The GPU column identifies the sampled rows. Both crossover samples comprise 128 sets each. Selection preceded training.
- [Discrete search](fit.py) uses the original one-sign flip schedule, 2,048 proposals, paired starts and acceptance draws, first exact or earliest best. The cached lookup evaluates parameter states. The objective compares observed bits only. Use 128 starts for the matched panels and 32 for the switches and crossover samples, with all crossover sets evaluated in the discrete search.
- [GPU training](reach.py) calls unmodified Reach2 with a shared input and output embedding, width 96, 12 registered levels, 3 active at length five and 83,235 active parameters. Four bits precede a separator. Only the two bit logits compete. Each fit uses full-batch Adam at 0.002 for 96 updates on the observed rows, with independent optimizer states. Seeds 101–116 are shared across tasks. All active tensors train. The final weights are scored. Reusing a start across tasks does not make the individual bits independent samples.
- [Scores](results.json) · [Counts](census.json) · [Capacity](capacity.csv) · [GPU configuration](reach_meta.json). The [local outputs](../../records/constraint_transfer_v1/) include fitted tables, sign assignments, masks and the per-set comparison. No large checkpoints are required.

Run from the evidence directory with NumPy and CUDA PyTorch. The original inputs are output/target_determination_v1/pairs.npy and plan.json, and output/functional_elimination_v1/results.json. The frozen CSV in this folder also records all observations and assignments to evaluation panels. Use a fresh output directory when preserving earlier runs.

```powershell
$folder = "experiments/constraint_transfer_v1"
foreach ($script in "census","plan","fit","reach","capacity","witness","analyse","check") {
    python -B -X utf8 "$folder/$script.py"
    if ($LASTEXITCODE -ne 0) { throw $script }
}
```

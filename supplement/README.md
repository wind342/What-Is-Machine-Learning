# When does an unseen answer leave?

Follow-up to [Table 1 in Paper 25](../What_Is_Machine_Learning.pdf#page=9) · [CPU replay](#replay) · [Results](results.json)

In PFH group 21, seed 106, Reach2 fitted all nine labels in each of two runs at update 22. The runs differed in one label. Their answers to five unseen questions differed in exactly the directions implied by the binary PFH family. At update 23 both runs still fitted every observation, yet two of the five distinctions disappeared.

The Paper 19 operator predicted both crossings before Adam took step 23. A positive margin selects answer 1.

| Query | Ninth label | Margin at 22 | Predicted at 23 | Measured at 23 |
|---|---:|---:|---:|---:|
| 0001 | 1 | +0.62225 | −0.58629 | −0.76849 |
| 0011 | 0 | −0.13008 | +0.15007 | +0.18919 |

The other arm stayed negative on 0001 and positive on 0011. The two runs now agreed on those questions. [All ten margins on each departure](departures.csv) include both arms and every query.

## From the final table to the trajectory

We replayed the [Paper 25 paired experiment](../evidence/experiments/constraint_transfer_v1/README.md) with the original Reach2. The sign network and the binary PFH cell specify two distinct sets of implications. In each source family the nine observations fix a unique table per arm. Switching one label reverses all five queried bits. These are reference directions specific to that family. Reach2 can represent all 65,536 tables on the four-bit domain.

All 12,320 final tables matched the original archive bit for bit. The table below follows the same pairs that fitted all nine labels in both arms at step 96. Each pair shares one initialization. A joint hit requires both nine-label fits and all five directed switches at the **same step**.

| Source family | Pairs fitted at 96 / starts | Ever switched all five as specified | Ever hit jointly | Joint at 96 |
|---|---:|---:|---:|---:|
| Sign | 4,077 / 4,112 | 226 | 0 | 0 |
| Binary PFH | 2,037 / 2,048 | 1,333 | 10 | 4 |

For sign, the 226 pairs produced 1,163 steps with the specified five switches. None coincided with both fits. Across 153,650 paired steps with both fits, the joint count stayed zero. At step 96, 130 pairs moved all five scores in the specified relative directions. Only six pairs switched all five answers, and each missed at least one direction.

For PFH, [the ten pairs](visits.csv) came from three of 128 designs. Six pairs in groups 2 and 21 lost the joint state by step 96. The four final hits all came from group 116 and stayed there from their first joint hit. Counting every joint state with an available next update gives 163 transitions. The five-answer pattern broke seven times, five while both nine-label fits persisted. The operator flagged seven of seven losses with zero false alarms in the other 156 transitions. On those seven departures the predicted post-update bit matched 69 of the 70 individual outputs. This diagnostic was chosen after inspecting the trajectories. Counts share designs, starts and successive states.

| Source | Same hard answer in both arms at 96 | Switch in specified direction | Opposite switch |
|---|---:|---:|---:|
| Sign | 14,980 | 2,617 | 2,788 |
| Binary PFH | 7,346 | 2,788 | 51 |

On PFH, 2,788 of 2,839 actual switches aligned. Always predicting a positive direction on these switches would match 2,265. Most queries retained the same hard answer in both arms.

## Local calculation

Let $z_U$ be the five unseen margins (logit 1 minus logit 0). At the current parameters form $g_t$ from cross-entropy on the nine observations only. With Adam moments $m_t,v_t$ before the update, set $v_{t+1}=0.999v_t+0.001g_t^2$. The local response in [Paper 19](https://github.com/wind342/functional-reachability-papers/blob/b65b2ddb7c7358ccba9df865d4edbc3b75988293/papers/19_The_Ordered_Functional_Operator.pdf) specializes to

$$
\widehat{\Delta z}_{U,t}=-0.002\,J_{U,t}
\frac{0.9m_t+0.1g_t}
{(1-0.9^{t+1})(\sqrt{v_{t+1}/(1-0.999^{t+1})}+10^{-8})}.
$$

The fraction is componentwise. A Jacobian-vector product evaluates the response before the actual optimizer step. The gradient includes the Jacobian of the observed rows. The second prediction drops only $0.9m_t$ in the numerator, retaining the same second moment and actual training trajectory. Both forecasts use fresh measured states at every update. Reference answers enter offline scoring only.

| Forecast | Direction accuracy | Relative L2 error |
|---|---:|---:|
| Full local response, 5,913,600 changes | 99.36% | 6.03% |
| Current gradient term alone | 64.10% | 57.55% |
| Difference of the two arms, 2,956,800 changes | 98.98% | 6.45% |

Copying the previous movement direction achieved 86.13% on steps 2–96 against 99.35% for the operator. On the 811,821 strict reversals identified afterwards, the current term alone got 99.63% and the full prediction 96.35%. The memory term helps overall and can lag at turns.

The full forecast crossed zero correctly on 364,981 of 369,512 actual switches, missing 4,531 and predicting 8,073 extra (98.77% recall, 97.84% precision). These counts concern individual updates in each arm. The five-switch test above compares two runs at the same time.

The first predicted difference between arms agreed with the **final** difference in direction on 61.49% of sign and 71.09% of PFH queries. Summing local responses along the measured path gave 97.74% and 98.61%. The latter calculation uses all 96 pre-update states. It recovered zero and three final five-switch hits, respectively, against zero and four observed.

## Replay

Run from the repository root with Python 3.10 or newer and NumPy.

```sh
python -B supplement/verify.py
```

[decisions.npz](decisions.npz) contains signed movements, binary answers and next-step forecasts, nine-label fit flags, final tables and query indices. The CPU script checks the reported directions, crossings, joint visits and departures against these records and the [frozen design](../evidence/records/constraint_transfer_v1/design.csv). The continuous margins needed for relative L2 errors and path sums come from the full GPU replay.

### Regenerate with CUDA

The original run used PyTorch 2.13.0+cu132 on an RTX 4060 Ti. Use a fresh copy for each run. The scripts read the same published evidence files and write to `supplement/output/`. The two raw traces are protected against overwriting. Exact replay checks can detect differences across software versions and hardware.

```sh
python -B supplement/replay.py
python -B supplement/replay.py --observations
python -B supplement/analyse.py
```

The original width-96 Reach2 uses three active levels on four bits and a separator, seeds 101–116, full-batch Adam and 96 steps. The second pass reads correctness on the nine training rows from the logits used for each gradient and checks final tables and margins against the first pass. Analysis checks all original tables and published counts. [Step counts](steps.csv) cover updates 1–96. The visit and departure files use the zero-based group identifiers of the original design. [Summary](results.json) records raw counts and errors. The local paired.csv contains single-query contrasts.

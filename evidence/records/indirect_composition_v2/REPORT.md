# Training constraints and attention in two-table composition

We train one predictor on F = g(f(q)) and a second on R = f(g(q)). Both see the same 17 symbols. No order flag, intermediate result or target is available at inference. Every conflict question has two distinct correct answers under the two rules.

![Accuracy by constraint fraction](constraint_sweep.png)

## Same question, both answers correct

For each unseen conflict question give credit only if the F-trained predictor returns F and the R-trained predictor returns R. This paired rate penalizes a fixed order preference. At 0% the two label sets are identical and the same trained model serves both roles. Its paired score is zero by construction. No order can be inferred from those labels.

| Distinguishing fraction | Rows | Dynamic | Position only | MLP | Reach2 | Dynamic − position (pp) |
|---|---:|---:|---:|---:|---:|---:|
| 0% | 0 | 0.00% | 0.00% | 0.00% | 0.00% | +0.00 |
| 1.5625% | 1,792 | 99.84% | 29.01% | 11.93% | 1.40% | +70.84 |
| 6.25% | 7,168 | 99.40% | 74.40% | 45.01% | 4.94% | +25.00 |
| 25% | 28,672 | 100.00% | 99.98% | 96.94% | 39.61% | +0.02 |
| 100% | 114,688 | 100.00% | 99.98% | 99.93% | 74.29% | +0.02 |

## Directional scores on unseen tables

F and R at 0% give the two choices of the shared model. For other rows they refer to the corresponding separately trained weights. Agreement accuracy is averaged over the two versions on a second held set of 8,960 questions where both orders coincide.

| Model | Fraction | F correct | R correct | Both correct / 8,960 | Agreement accuracy |
|---|---|---:|---:|---:|---:|
| Dynamic attention | 0% | 78.02% | 19.44% | 0 | 100.00% |
| Dynamic attention | 1.5625% | 99.90% | 99.94% | 8,946 | 100.00% |
| Dynamic attention | 6.25% | 100.00% | 99.40% | 8,906 | 100.00% |
| Dynamic attention | 25% | 100.00% | 100.00% | 8,960 | 100.00% |
| Dynamic attention | 100% | 100.00% | 100.00% | 8,960 | 100.00% |
| Position only | 0% | 32.88% | 29.51% | 0 | 96.51% |
| Position only | 1.5625% | 68.64% | 44.40% | 2,599 | 97.63% |
| Position only | 6.25% | 80.92% | 91.76% | 6,666 | 98.97% |
| Position only | 25% | 99.99% | 99.99% | 8,958 | 100.00% |
| Position only | 100% | 100.00% | 99.98% | 8,958 | 98.77% |
| MLP | 0% | 29.32% | 13.85% | 0 | 97.78% |
| MLP | 1.5625% | 39.72% | 42.92% | 1,069 | 96.99% |
| MLP | 6.25% | 67.08% | 68.47% | 4,033 | 98.08% |
| MLP | 25% | 98.30% | 98.59% | 8,686 | 99.85% |
| MLP | 100% | 100.00% | 99.93% | 8,954 | 93.91% |
| Reach2 | 0% | 0.20% | 99.27% | 0 | 99.99% |
| Reach2 | 1.5625% | 1.43% | 99.22% | 125 | 99.58% |
| Reach2 | 6.25% | 4.96% | 99.91% | 443 | 99.07% |
| Reach2 | 25% | 39.62% | 99.97% | 3,549 | 89.97% |
| Reach2 | 100% | 74.29% | 100.00% | 6,656 | 83.70% |

## Training fit and transfer over time

The first two percentages refer to the distinguishing and ambiguous training subsets at epoch 48. Later columns refer to all unseen conflict questions, scored under the trained order.

| Model | Fraction | Order | Fit distinguishing | Fit ambiguous | Epoch 4 | 16 | 32 | 48 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Dynamic attention | 1.5625% | forward | 100.00% | 100.00% | 99.51% | 99.88% | 99.89% | 99.90% |
| Dynamic attention | 1.5625% | reverse | 100.00% | 100.00% | 99.62% | 99.92% | 99.94% | 99.94% |
| Dynamic attention | 6.25% | forward | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| Dynamic attention | 6.25% | reverse | 100.00% | 100.00% | 95.86% | 98.97% | 99.36% | 99.40% |
| Dynamic attention | 25% | forward | 100.00% | 100.00% | 99.77% | 100.00% | 100.00% | 100.00% |
| Dynamic attention | 25% | reverse | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| Dynamic attention | 100% | forward | 100.00% | — | 100.00% | 100.00% | 100.00% | 100.00% |
| Dynamic attention | 100% | reverse | 100.00% | — | 100.00% | 100.00% | 100.00% | 100.00% |
| Position only | 1.5625% | forward | 100.00% | 100.00% | 15.84% | 45.66% | 64.36% | 68.64% |
| Position only | 1.5625% | reverse | 100.00% | 100.00% | 15.03% | 34.14% | 42.76% | 44.40% |
| Position only | 6.25% | forward | 100.00% | 100.00% | 16.34% | 46.12% | 73.29% | 80.92% |
| Position only | 6.25% | reverse | 100.00% | 100.00% | 14.11% | 54.40% | 88.71% | 91.76% |
| Position only | 25% | forward | 100.00% | 100.00% | 13.59% | 97.81% | 99.99% | 99.99% |
| Position only | 25% | reverse | 100.00% | 100.00% | 13.93% | 99.61% | 99.99% | 99.99% |
| Position only | 100% | forward | 100.00% | — | 12.59% | 60.27% | 100.00% | 100.00% |
| Position only | 100% | reverse | 100.00% | — | 12.71% | 35.77% | 99.84% | 99.98% |
| MLP | 1.5625% | forward | 95.81% | 100.00% | 12.04% | 33.37% | 38.48% | 39.72% |
| MLP | 1.5625% | reverse | 95.98% | 100.00% | 12.69% | 36.38% | 41.85% | 42.92% |
| MLP | 6.25% | forward | 99.99% | 100.00% | 12.04% | 45.02% | 63.58% | 67.08% |
| MLP | 6.25% | reverse | 100.00% | 100.00% | 12.52% | 45.56% | 64.56% | 68.47% |
| MLP | 25% | forward | 100.00% | 100.00% | 10.48% | 83.77% | 97.51% | 98.30% |
| MLP | 25% | reverse | 100.00% | 100.00% | 10.60% | 84.16% | 98.23% | 98.59% |
| MLP | 100% | forward | 100.00% | — | 12.87% | 99.98% | 100.00% | 100.00% |
| MLP | 100% | reverse | 100.00% | — | 12.05% | 98.33% | 99.91% | 99.93% |
| Reach2 | 1.5625% | forward | 54.85% | 99.96% | 12.23% | 1.96% | 1.18% | 1.43% |
| Reach2 | 1.5625% | reverse | 100.00% | 100.00% | 13.45% | 95.64% | 99.06% | 99.22% |
| Reach2 | 6.25% | forward | 23.95% | 99.79% | 11.74% | 4.94% | 4.48% | 4.96% |
| Reach2 | 6.25% | reverse | 100.00% | 100.00% | 13.98% | 97.77% | 99.89% | 99.91% |
| Reach2 | 25% | forward | 55.19% | 85.96% | 11.50% | 20.64% | 32.35% | 39.62% |
| Reach2 | 25% | reverse | 100.00% | 100.00% | 12.41% | 97.92% | 99.94% | 99.97% |
| Reach2 | 100% | forward | 77.69% | — | 12.94% | 26.96% | 58.92% | 74.29% |
| Reach2 | 100% | reverse | 100.00% | — | 12.35% | 29.04% | 99.99% | 100.00% |

## Paper 19 response on fixed questions

The measurement uses the same counterfactual training panel in every cell. At frozen weights, h is the gradient of the mean held F-minus-R logit. Gradients b and c are from cross-entropy on 7,168 training-bank conflict rows labeled F and R. Only 1,792 of these occur in the lowest nonzero mixture and none at 0%. The rates −h·b and −h·c are virtual first-order rates at Q = I. For the same panel, c−b equals the gradient of its mean logit margin. Cosine measures alignment of h with c−b. It does not measure accuracy or predict the full Adam trajectory. A positive contrast can occur even if both rates have the same sign.

| Model | Fraction | Order | Initial cosine | Epoch 4 | Epoch 48 | F rate at 48 | R rate at 48 |
|---|---|---|---:|---:|---:|---:|---:|
| Dynamic attention | 0% | agree | -0.0317 | 0.9847 | 0.9842 | 45.925 | -55.873 |
| Dynamic attention | 1.5625% | forward | -0.0317 | 0.9912 | 0.9888 | 0.027717 | -21.675 |
| Dynamic attention | 1.5625% | reverse | -0.0317 | 0.9918 | 0.9961 | 21.566 | -0.012674 |
| Dynamic attention | 6.25% | forward | -0.0317 | 0.9958 | 0.9949 | 0.00037713 | -21.529 |
| Dynamic attention | 6.25% | reverse | -0.0317 | 0.9932 | 0.9916 | 24.156 | -0.00072371 |
| Dynamic attention | 25% | forward | -0.0317 | 0.9915 | 0.9952 | 0.00038383 | -21.61 |
| Dynamic attention | 25% | reverse | -0.0317 | 0.9976 | 0.9977 | 21.124 | -0.00036184 |
| Dynamic attention | 100% | forward | -0.0317 | 0.9989 | 0.9989 | 0.00040271 | -21.866 |
| Dynamic attention | 100% | reverse | -0.0317 | 0.9987 | 0.9987 | 21.946 | -0.00039068 |
| Position only | 0% | agree | -0.0209 | 0.7724 | 0.8093 | 75.311 | -81.566 |
| Position only | 1.5625% | forward | -0.0209 | 0.5287 | 0.8957 | 62.851 | -144.65 |
| Position only | 1.5625% | reverse | -0.0209 | 0.8168 | 0.8333 | 92.578 | -37.031 |
| Position only | 6.25% | forward | -0.0209 | 0.7711 | 0.8543 | 0.8409 | -201.79 |
| Position only | 6.25% | reverse | -0.0209 | 0.7567 | 0.8987 | 196.14 | -0.16426 |
| Position only | 25% | forward | -0.0209 | 0.7850 | 0.8520 | 0.00090569 | -47.377 |
| Position only | 25% | reverse | -0.0209 | 0.8407 | 0.8635 | 59.298 | -0.0047997 |
| Position only | 100% | forward | -0.0209 | 0.0181 | 0.9567 | -8.2293e-05 | -107.35 |
| Position only | 100% | reverse | -0.0209 | -0.1171 | 0.8445 | 68.645 | -0.019718 |
| MLP | 0% | agree | -0.1002 | 0.1392 | 0.8519 | -227.55 | -337.72 |
| MLP | 1.5625% | forward | -0.1002 | 0.1578 | 0.5687 | -2.2927 | -10.498 |
| MLP | 1.5625% | reverse | -0.1002 | 0.1218 | 0.6915 | 16.149 | 4.7207 |
| MLP | 6.25% | forward | -0.1002 | 0.2011 | 0.5816 | 0.023017 | -8.8732 |
| MLP | 6.25% | reverse | -0.1002 | 0.1545 | 0.7153 | 11.575 | -0.05673 |
| MLP | 25% | forward | -0.1002 | 0.2005 | 0.8445 | 0.0096418 | -26.704 |
| MLP | 25% | reverse | -0.1002 | 0.1465 | 0.9232 | 45.058 | 0.0020215 |
| MLP | 100% | forward | -0.1002 | 0.0489 | 0.9816 | 0.010182 | -375.88 |
| MLP | 100% | reverse | -0.1002 | -0.1277 | 0.9806 | 376.95 | -0.009495 |
| Reach2 | 0% | agree | 0.0855 | 0.4440 | 0.9157 | 678.5 | -1.6854 |
| Reach2 | 1.5625% | forward | 0.0855 | 0.3962 | 0.8482 | 121.89 | -46.417 |
| Reach2 | 1.5625% | reverse | 0.0855 | 0.5951 | 0.8758 | 438.45 | 0.80593 |
| Reach2 | 6.25% | forward | 0.0855 | 0.4545 | 0.6887 | 27.714 | -37.925 |
| Reach2 | 6.25% | reverse | 0.0855 | 0.6081 | 0.8801 | 392.01 | -0.0099256 |
| Reach2 | 25% | forward | 0.0855 | 0.6731 | 0.7474 | 8.8746 | -30.195 |
| Reach2 | 25% | reverse | 0.0855 | 0.4332 | 0.8868 | 782.75 | -0.0081427 |
| Reach2 | 100% | forward | 0.0855 | 0.2262 | 0.8133 | 7.2823 | -74.889 |
| Reach2 | 100% | reverse | 0.0855 | 0.1739 | 0.9226 | 449.13 | 0.01231 |

## Checks and scope

The two split banks used 36,224 and 4,096 permutations with zero overlap in either role. All 36 saved checkpoints reproduced the training counts and every held prediction. Nine are the original 48-epoch endpoints. The longer Reach2 continuation is excluded. The same seed, shuffle, learning-rate schedule and update count apply to every cell. One run per condition does not estimate seed variability.

[Protocol](../../experiments/indirect_composition_v2/README.md) · [Paired scores](paired.csv) · [Training fit](fit.csv) · [All checkpoints](trajectories.csv)

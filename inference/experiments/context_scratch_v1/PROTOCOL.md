# Does an autonomous draft transmit information from earlier context?

Input is the first 11 sites of a coherent walk from implicit_context_v1.
The only training target is site 12. Reserve all held cycles and all
primitive period-six words as before. This is a new final-answer-only
study on the same task. Do not compare its scores to full-stream training
as a controlled effect.

Cross full or last-five input with direct, constant padding of length 1,
2 or 4, and free binary writing of length 1, 2 or 4. Last-five replaces
the first six sites with the same reserved ID, preserving all positions.
Constant pads use another reserved ID. The shared vocabulary is 11 site
IDs, a history mask, a blank, and two draft symbols. Normalize over the
allowed alphabet for each output role. No period, move or hidden answer
enters a model. Neither bit has an assigned meaning.

Independent training from identical starts within architecture and seed,
with identical batches. Use the parent non-addressing Reach2 (width 160,
random H, 12 cells, four active) and 2-block causal Transformer (128,
4 heads). Seeds 101-103. Use 3072 Adam updates of 96 walks equally split
between periods, cycling through independently shuffled permutations of
each pool. Betas .9/.98, no decay, linear warmup 96 steps to .001,
cosine to .0001. Keep final weights. Monitor earlier fit without selection.
Equal presentations and updates, unequal arithmetic. Exact log marginal
over all discrete drafts during training. A shared prefix tree computes the
same causal functions as separate chains. Score only greedy generation,
with the full available prompt visible at every step.

Primary outcomes: next-site accuracy averaged equally across held periods
four and five, and full six-site success with fresh drafts at every step
of a rolling 11-site window. Report transfer to period six separately.
Compare free to the same length of blanks and to direct. Use paired seed
results. Also intervene on each frozen free model with its best constant
draft selected by period-balanced training accuracy.

On all 396 matched pairs with equal five-symbol suffix and opposite correct
answers, exchange the two autonomous drafts with the readers frozen. Report
how often both initially succeed, how often they write different drafts,
and whether both then follow the exchanged draft, retain both decisions
or do something else. Score the read with the first six sites masked and
the original draft preserved. This last intervention is out of distribution
for the full reader. Also measure the information available in the suffix
and draft by grouping identical inputs. Count matching pairs only as
descriptive contrasts, not independent replicates. Short models with
identical inputs must never get both members right.

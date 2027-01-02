# Can ordinary sequence continuation induce an unseen local rule?

Only next-symbol loss on all 16 successive transitions of a 17-symbol stream.
No other input, annotations, demonstration rows or special positions. Symbols
are opaque IDs 0 through 10. The generating operation and its period are
never model features. The task tests continuation of new rules within a
structured source. It does not test natural text or arbitrary instruction following.

## Data

In C a walker moves around a ring of 11 sites. Each stream repeats one
primitive word of four or five moves drawn from -2,-1,+1,+2. Exclude all
rotations of each held word from training. Group code shifts as well to
balance move frequencies. Test all starting sites and phases. In B reshuffle
successive blocks across streams of the same period, leaving each block
intact. B and C have exactly the same symbol and adjacent pair histograms
at every time in every batch. A uses independent uniform symbols per stream,
balanced by ring translation. Paired seeds use identical C base draws and
B shuffles across architectures. Half the base draws have each period.

## Evaluation fixed before fitting

Use independent full fits of non-addressing Reach2 with nonzero H and the
causal two-block Transformer from the context-density study. Seeds 101-103.
Batch 176, 4000 Adam updates, betas 0.9 and 0.98, no weight decay. Warm
up for 100 steps to 0.001 then cosine to 0.0001. Evaluate the last weights.
Inspect earlier in-support and held scores to distinguish non-acquisition.
Keep the new weights local.

* Primary outcome: next token after 11 observed symbols on held rules, by
  period and averaged equally across the two periods. Also generate the
  remaining six tokens greedily with no true token fed back.
* Compare to all supported rules, measure the curve with prefix length, and
  isolate cases where the target has never appeared in the supplied text.
* Pair a four-beat and a five-beat history whenever their last five symbols
  match but their next symbols differ. Enumerate all such pairs. Any function
  confined to that suffix gets zero jointly. Compare against single fixed lags.
* Probe primitive period six, unseen as a period, as a separate stress test.
  Here the reference is continuation from the actual generator. Do not
  interpret the within-family test as extrapolation to a new period.
* A word means a cycle of moves. Recovering its predictions does not identify
  a particular internal algorithm. Test rows share rules, phases and sites.
  Use paired seed results, not independent-trials inference over rows.

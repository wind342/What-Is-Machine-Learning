# Drafting only after training

Given eleven sites x, always score site 12. Compare predictions for the same
weights, input and target. No optimization, changed positions in the backbone,
auxiliary reader, intermediate label, teacher forcing or learned stopping rule.
All starts 101–103 of each architecture enter both panels.

* Primary: context_scratch_v1 full_direct. Only the first 11 sites entered
  training and only site 12 was scored (3072 updates). No writes or blanks.
  Reuse the previous two-symbol draft interface at test only. The two reserved
  symbols have never been taught a role. Force 1, 2 (central contrast), or 4
  greedy binary choices, then give the usual answer. Also allow immediate
  answering by greedy choice over sites and bits until a site or the cap of
  four. The site and bit scores have never been trained against each other.
* Both panels: write 1, 2 or 4 ordinary site symbols greedily. The first is
  necessarily the direct prediction. Read either [x,write] or [write,x] (a
  second call restating the original prompt after the draft). Also score
  [x,write] against the corresponding later site separately as a time-shift
  diagnostic. This diagnostic is never an answer to the original question.
* Replication: implicit_context_v1 C, ordinary next-site prediction throughout
  17-site walks for 4000 updates. No special draft tokens or draft objective.
  All read lengths are familiar here. The original 11-site question remains
  fixed. No model has been instructed to reinterpret a continuation as notes.
* On every fixed length/order compare own writing with an equal-length
  draft reassigned by a fixed random single cycle within each evaluation
  bank. Hold the prompt fixed. Include a constant blank on full_direct.
  Substitutions are diagnostic, never used to select answers.

Primary score: equal weight to held periods 4 and 5, mean across all starts.
Report raw paired corrections and regressions separately. Also test transfer
to period 6. Keep all lengths, no test selection. Compare independently
trained draft results only for context. The sole test-time freedom is the
choice of symbols in the stated decoding policy. Report the optional route
separately. No automatic end-of-draft convention exists in training.

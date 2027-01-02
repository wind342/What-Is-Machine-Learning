# Training coverage and continuation

Keep the original 704 and 2,860 held walks, including every phase and
translation. Test site 12 from 11 site IDs. Freeze the last update, report
each of seeds 101, 102, 103 and weight periods equally. Report six consecutive
greedy predictions and joint success on 396 pairs. These follow-ups use a
known split and the parent records stay intact. No forecast formula or cycle
length enters either model.

First contrast: allow additional moves -3 and +3 during training. Retain
only primitive cycles, remove all original held cycles including rotations.
Keep the same ring, vocabulary, model, stream lengths, batch size, Adam
schedule, 4,000 updates and 88 walks of each period per batch. Use the
original next-site loss on all 16 predictions. Record overlap at all offsets.
The parent random and reshuffled and coherent results remain separate.

After the first 4000-step coherent results, test a longer schedule. Start
from the original initializations, repeat the very same sequence of 4000
batches three times, with a single 100-step warm-up and cosine decay over
the remaining updates. Use the final state after 12000 steps. The inherited
monitoring CSV covers only the first 4000 steps. Score the saved final state
separately by greedy prefix-only generation. The primary coverage comparison
remains the matched 4000-step comparison.

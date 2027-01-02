# What Is Machine Learning? Supplement on dynamic transport

Extract the archive. Run `python -B supplement.py` with Python 3.10+.
No third-party packages are needed for the checks. The script verifies the
complete binary certificates and computes the reported language results
from per-seed records. It checks counts and margins in the composition log.

* In attention_family_v1, tables.csv stores one row per decision function
  in lexicographic (query, first bit, second bit) order. Blank entries
  denote unreachable tables. count.py constructs and replays witnesses.
  verify.py tests signs with integers and checks the real-parameter upper
  bound by enumerating forbidden alternating triples.
* original.py contains the uniform-weight construction. To repeat the
  forward evaluations with NumPy and PyTorch 2.13, use a fresh copy
  without original.csv. From the extracted root run
  `python -c "import numpy as np, experiments.indirect_composition_v1.task as t; t.OUT.mkdir(parents=True,exist_ok=True); np.savez(t.OUT/'inputs.npz',**t.make())"`
  and then `python -B experiments/attention_family_v1/original.py`.
* For WikiText-103, reach, route and transformer denote Reach2, Reach3
  and the Transformer. The recorded metrics and selected implementation
  files document the interventions. The weight hashes identify the original
  checkpoints. The archive supports aggregate verification, not language
  retraining. It omits corpus files, tokenizer, checkpoints and training
  infrastructure. The protocol uses raw v1 from
  [Salesforce WikiText](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-103-raw-v1).
  The cache increment counts two 32-component FP32 vectors for 4,096 positions.
  The comparison uses a 3,840-token prefill and the next 256 tokens of the
  same held text. History edits use the unedited continuation for scoring.
  Different edited prefixes have no independent labels.

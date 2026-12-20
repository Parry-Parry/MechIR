# TransformerLens 2 baselines

Recorded on TransformerLens 2.17.0 / transformers 4.57.6 / torch 2.14.1,
CPU, before the TransformerLens 4 refactor. They are the reference the
refactor has to reproduce: once the vendored encoder path is deleted there
is no way to regenerate them.

* `cat_head_patching.json` — `cross-encoder/ms-marco-MiniLM-L-6-v2`, all 72
  heads patched from a clean into a corrupted run, plus both baselines.
* `dot_head_patching.json` — `sentence-transformers/msmarco-bert-base-dot-v5`,
  all 144 heads, same protocol.
* `cat_activations.npz` — per-layer `hook_z` and `hook_pattern` for four
  query/document pairs.

Clean and corrupted inputs are fixed in `scripts/tl4/patch_compare.py` and
`scripts/tl4/patch_dot.py`. Agreement to ~1e-5 absolute is the bar; the two
stacks were measured at 1.04e-05 (Cat) and 1.22e-04 (Dot) before any
refactor, so anything materially larger is a regression rather than
arithmetic.

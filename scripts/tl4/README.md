# TransformerLens 4 port spikes

Scripts behind the measurements in `docs/upgrading.md`. Each runs in both
stacks so results can be diffed rather than argued about.

    # baseline, this repo's environment (TL2)
    uv run --no-sync python scripts/tl4/patch_compare.py tl2 /tmp/cat_tl2.json

    # TL4, a throwaway environment
    uv venv /tmp/tl4env && uv pip install --python /tmp/tl4env/bin/python transformer_lens==4.3.0
    /tmp/tl4env/bin/python scripts/tl4/patch_compare.py tl4 /tmp/cat_tl4.json

* `tl4_spike.py` — boots the three ranker checkpoints, the architecture table
* `dump_acts.py` — per-hook activations for `Cat`, both stacks
* `patch_compare.py` — head patching for `Cat`
* `patch_dot.py` — head patching for `Dot`

`patch_compare.py` carries the pooler/classifier re-attachment the bridge
needs, which is the reference for how the port should handle it.

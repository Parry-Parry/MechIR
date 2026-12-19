"""Position-resolved patching must reproduce TransformerLens 2.

Regression: where TransformerLens 4 delegates attention to HuggingFace (BERT,
T5) it discards edits to ``hook_pattern``, so the ``pattern`` half of every
``head_by_pos`` map was silently zero. ``head_all`` was unaffected, which is
why the other baselines did not notice.
"""

import runpy
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).parents[2]
BASELINE = ROOT / "test/fixtures/tl2_baseline/head_by_pos.npz"


@pytest.mark.parametrize("family", ["cat", "monot5"])
def test_head_by_pos_matches_the_tl2_baseline(family, monkeypatch):
    monkeypatch.setenv("MECHIR_DEVICE", "cpu")
    dump = runpy.run_path(str(ROOT / "scripts/tl4/dump_head_by_pos.py"))
    expected = np.load(BASELINE)[family]

    got = dump[f"{family}_map"]()

    assert np.abs(expected[1]).max() > 1e-2, "the baseline pattern plane is empty"
    assert np.abs(got - expected).max() < 1e-3

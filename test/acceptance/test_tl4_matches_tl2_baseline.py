"""The TransformerLens 4 refactor must reproduce the TransformerLens 2 numbers.

`test/fixtures/tl2_baseline/` was recorded on 2.17.0 before the vendored
encoder path was deleted. It cannot be regenerated, so these are the only
tests that can tell a refactor which preserved behaviour from one which
did not.

The two stacks were measured at 1.04e-05 (Cat) and 1.22e-04 (Dot)
agreement before any refactoring, so the tolerances here are set just above
that: anything larger is a regression, not arithmetic.
"""

import json
from pathlib import Path

import pytest
import torch

FIXTURES = Path(__file__).parent.parent / "fixtures" / "tl2_baseline"

CAT_CK = "cross-encoder/ms-marco-MiniLM-L-6-v2"
DOT_CK = "sentence-transformers/msmarco-bert-base-dot-v5"
QUERY = "what is a cat"
CLEAN_DOC = "A cat is a small domesticated carnivorous mammal."
CORRUPT_DOC = "A dog is a small domesticated carnivorous mammal."


@pytest.fixture(scope="module")
def cat_baseline():
    return json.loads((FIXTURES / "cat_head_patching.json").read_text())


@pytest.fixture(scope="module")
def cat_model():
    from mechir import Cat

    return Cat(CAT_CK, device="cpu")


def test_cat_scores_match_the_tl2_baseline(cat_model, cat_baseline):
    tok = cat_model.tokenizer
    clean = tok([QUERY], [CLEAN_DOC], return_tensors="pt")
    corrupt = tok([QUERY], [CORRUPT_DOC], return_tensors="pt")

    with torch.no_grad():
        s_clean, _ = cat_model.score(dict(clean))
        s_corrupt, _ = cat_model.score(dict(corrupt))

    assert float(s_clean.flatten()[0]) == pytest.approx(cat_baseline["clean"], abs=1e-4)
    assert float(s_corrupt.flatten()[0]) == pytest.approx(
        cat_baseline["corrupt"], abs=1e-4
    )


def test_cat_head_patching_matches_the_tl2_baseline(cat_model, cat_baseline):
    """Every head, not a sample: a port can be right on average and wrong
    on the heads an interpretability result would actually name."""
    tok = cat_model.tokenizer
    clean = tok([QUERY], [CLEAN_DOC], return_tensors="pt")
    corrupt = tok([QUERY], [CORRUPT_DOC], return_tensors="pt")

    with torch.no_grad():
        _, cache = cat_model.score(dict(clean), cache=True)

    n_layers = cat_model.cfg.n_layers
    n_heads = cat_model.cfg.n_heads
    worst, worst_head = 0.0, None

    for layer in range(n_layers):
        name = f"blocks.{layer}.attn.hook_z"
        clean_z = cache[name]
        for head in range(n_heads):

            def hook(z, hook, _h=head, _c=clean_z):
                z[:, :, _h, :] = _c[:, :, _h, :].to(z.device, z.dtype)
                return z

            with torch.no_grad():
                out = cat_model.run_with_hooks(
                    corrupt["input_ids"],
                    corrupt["attention_mask"],
                    corrupt.get("token_type_ids"),
                    fwd_hooks=[(name, hook)],
                )
            got = float(out.flatten()[0])
            expected = cat_baseline["patched"][f"L{layer}H{head}"]
            diff = abs(got - expected)
            if diff > worst:
                worst, worst_head = diff, f"L{layer}H{head}"

    assert worst < 1e-3, (
        f"head patching diverged from the TL2 baseline by {worst:.3e} "
        f"at {worst_head}; the two stacks agreed to 1.04e-05 before the "
        "refactor, so this is a behaviour change"
    )


def test_cat_head_ranking_is_unchanged(cat_model, cat_baseline):
    """The ordering is what an interpretability claim rests on, and it can
    change while every individual score stays within tolerance."""
    tok = cat_model.tokenizer
    clean = tok([QUERY], [CLEAN_DOC], return_tensors="pt")
    corrupt = tok([QUERY], [CORRUPT_DOC], return_tensors="pt")

    with torch.no_grad():
        _, cache = cat_model.score(dict(clean), cache=True)

    scores = {}
    for layer in range(cat_model.cfg.n_layers):
        name = f"blocks.{layer}.attn.hook_z"
        clean_z = cache[name]
        for head in range(cat_model.cfg.n_heads):

            def hook(z, hook, _h=head, _c=clean_z):
                z[:, :, _h, :] = _c[:, :, _h, :].to(z.device, z.dtype)
                return z

            with torch.no_grad():
                out = cat_model.run_with_hooks(
                    corrupt["input_ids"],
                    corrupt["attention_mask"],
                    corrupt.get("token_type_ids"),
                    fwd_hooks=[(name, hook)],
                )
            scores[f"L{layer}H{head}"] = float(out.flatten()[0])

    got = sorted(scores, key=lambda k: -scores[k])[:10]
    expected = sorted(
        cat_baseline["patched"], key=lambda k: -cat_baseline["patched"][k]
    )[:10]
    assert got == expected, (
        f"top-10 head ranking changed\n  was {expected}\n  now {got}"
    )

"""Interaction arithmetic and guards, without loading a reader.

`hop_effects` and `subset_effects` validate their arguments before touching
the reader, so the guards are testable with `reader=None` -- passing a real
model would only make these slower. The end-to-end behaviour against a
reader lives in test/acceptance/test_multihop_model.py.
"""

import pytest

from mechir.rag.context import Context, DocumentSpan
from mechir.rag.multihop import (
    ADDITIVE_TOLERANCE,
    MAX_LATTICE_HOPS,
    classify_interaction,
    hop_effects,
    subset_effects,
)


def context_with_ranks(ranks):
    """A `Context` carrying spans at ``ranks`` and nothing else real.

    Only `spans` is read by the validation paths under test.
    """
    spans = [
        DocumentSpan(candidate=rank, rank=rank, start=10 * rank, end=10 * rank + 5)
        for rank in ranks
    ]
    return Context(input_ids=None, spans=spans, answer_start=None, text="")


# -- classification --------------------------------------------------------


def test_super_additive_interaction_is_chaining():
    effects = {"interaction": ADDITIVE_TOLERANCE + 0.1}
    assert classify_interaction(effects) == "chaining"


def test_sub_additive_interaction_is_redundant():
    effects = {"interaction": -ADDITIVE_TOLERANCE - 0.1}
    assert classify_interaction(effects) == "redundant"


@pytest.mark.parametrize("interaction", [0.0, ADDITIVE_TOLERANCE * 0.5])
def test_small_interaction_is_additive(interaction):
    assert classify_interaction({"interaction": interaction}) == "additive"


def test_the_tolerance_boundary_is_additive_not_chaining():
    """Exactly at the tolerance must not count as an effect.

    The comparison is strict, so a run that happens to land on the boundary
    is reported as the weaker claim rather than the stronger one.
    """
    assert classify_interaction({"interaction": ADDITIVE_TOLERANCE}) == "additive"
    assert classify_interaction({"interaction": -ADDITIVE_TOLERANCE}) == "additive"


def test_tolerance_is_overridable():
    effects = {"interaction": 0.2}
    assert classify_interaction(effects, tolerance=0.1) == "chaining"
    assert classify_interaction(effects, tolerance=1.0) == "additive"


# -- guards ----------------------------------------------------------------


@pytest.mark.parametrize("ranks", [[], [3]])
def test_hop_effects_needs_two_ranks_to_have_an_interaction(ranks):
    with pytest.raises(ValueError, match="at least two ranks"):
        hop_effects(None, context_with_ranks([0, 1, 2, 3]), ranks)


def test_duplicate_ranks_collapse_before_the_two_rank_check():
    """`[3, 3]` is one document named twice, not a two-hop set."""
    with pytest.raises(ValueError, match="at least two ranks"):
        hop_effects(None, context_with_ranks([0, 1, 2, 3]), [3, 3])


def test_hop_effects_rejects_a_rank_not_in_the_context():
    with pytest.raises(ValueError) as excinfo:
        hop_effects(None, context_with_ranks([0, 1]), [0, 7])

    message = str(excinfo.value)
    # The message has to name both the bad rank and what was available, or
    # the caller cannot tell an off-by-one from a wrong context.
    assert "[7]" in message
    assert "[0, 1]" in message


def test_subset_effects_refuses_an_exponential_lattice():
    ranks = list(range(MAX_LATTICE_HOPS + 1))
    with pytest.raises(ValueError) as excinfo:
        subset_effects(None, context_with_ranks(ranks), ranks)

    message = str(excinfo.value)
    # It must say how expensive the refused call would have been, and point
    # at the cheaper alternative.
    assert str(2 ** len(ranks)) in message
    assert "hop_effects" in message


def test_subset_effects_rejects_a_rank_not_in_the_context():
    with pytest.raises(ValueError, match=r"\[9\]"):
        subset_effects(None, context_with_ranks([0, 1]), [0, 9])

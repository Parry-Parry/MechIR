"""The position-id arithmetic behind continuous order.

No model: these pin the index bookkeeping, which is where a position
intervention silently becomes a no-op or a corruption. The behaviour they
guard end to end lives in test/acceptance/test_soft_order_model.py.
"""

import pytest
import torch

from mechir.rag import (
    document_position_ids,
    equal_length_spans,
    permutation_offsets,
    reordered_position_ids,
)
from mechir.rag.context import Context, DocumentSpan


def context(lengths, prefix=2, suffix=3) -> Context:
    """A context with document spans of the given token lengths."""
    spans, start = [], prefix
    for rank, length in enumerate(lengths):
        spans.append(
            DocumentSpan(candidate=rank, rank=rank, start=start, end=start + length)
        )
        start += length
    total = start + suffix
    return Context(input_ids=torch.zeros(1, total, dtype=torch.long), spans=spans)


# -- offsets ---------------------------------------------------------------


def test_zero_offsets_are_the_default_positions():
    ctx = context([3, 4])

    assert torch.equal(
        document_position_ids(ctx, [0, 0])[0], torch.arange(ctx.length).float()
    )


def test_only_the_named_spans_move():
    """The question keeps its position, so a document moves relative to it."""
    ctx = context([3, 4])

    moved = document_position_ids(ctx, [10, 0])[0]

    assert moved[2:5].tolist() == [12.0, 13.0, 14.0]
    assert moved[5:9].tolist() == [5.0, 6.0, 7.0, 8.0]
    assert moved[0].item() == 0.0 and moved[-1].item() == float(ctx.length - 1)


def test_offsets_may_be_fractional():
    """The whole point: a document can sit at position 2.5."""
    ctx = context([2])

    assert document_position_ids(ctx, [0.5])[0][2:4].tolist() == [2.5, 3.5]


def test_offset_count_is_checked():
    with pytest.raises(ValueError, match="expected 2 offsets"):
        document_position_ids(context([2, 2]), [0.0])


# -- block relayout --------------------------------------------------------


def test_identity_order_is_the_default_positions():
    ctx = context([3, 4, 5])

    assert torch.equal(
        reordered_position_ids(ctx, [0, 1, 2])[0], torch.arange(ctx.length).float()
    )


def test_relayout_is_a_bijection_for_unequal_spans():
    """Why this exists: `permutation_offsets` overlaps when lengths differ."""
    ctx = context([3, 7, 5])

    positions = reordered_position_ids(ctx, [2, 0, 1])[0]

    assert torch.equal(torch.sort(positions).values, torch.arange(ctx.length).float())


def test_relayout_gives_each_document_its_targets_block():
    ctx = context([2, 3], prefix=1, suffix=1)
    # Reversed: the 3-token document takes the first block [1, 4), and the
    # 2-token document follows at [4, 6).
    positions = reordered_position_ids(ctx, [1, 0])[0]

    assert positions[1:3].tolist() == [4.0, 5.0]
    assert positions[3:6].tolist() == [1.0, 2.0, 3.0]


def test_relayout_leaves_everything_outside_the_documents_alone():
    ctx = context([2, 2], prefix=2, suffix=2)

    positions = reordered_position_ids(ctx, [1, 0])[0]

    assert positions[:2].tolist() == [0.0, 1.0]
    assert positions[-2:].tolist() == [6.0, 7.0]


def test_relayout_rejects_a_non_permutation():
    with pytest.raises(ValueError, match="not a permutation"):
        reordered_position_ids(context([2, 2]), [0, 0])


# -- the equal-length caveat ----------------------------------------------


def test_equal_length_spans_detects_the_exact_case():
    assert equal_length_spans(context([4, 4, 4]))
    assert not equal_length_spans(context([4, 5]))


def test_permutation_offsets_overlap_when_lengths_differ():
    """The defect that motivated `reordered_position_ids`.

    Swapping a 2-token and a 5-token document by start offset leaves two
    documents claiming the same positions, which is positional
    incoherence rather than a reordering.
    """
    ctx = context([2, 5], prefix=0, suffix=0)

    positions = document_position_ids(ctx, permutation_offsets(ctx, [1, 0]))[0]

    assert sorted(positions.tolist()) != list(range(ctx.length))

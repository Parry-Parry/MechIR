"""Order as a continuous variable, via rotary position encodings.

`soft_boundary` relaxes which documents are *included* and says order
cannot be relaxed: "a document's rank is a property of the token
sequence, and there is no continuous version of sitting in two places at
once". That is true of the token sequence and false of the positions.

A rotary model reads position only through `position_ids`, which enter
RoPE as an angle. Nothing requires them to be integers, and because RoPE
is a function of *relative* position, displacing one document's positions
while the rest stay put changes the geometry continuously. A document can
sit at position 2.5.

So order splits into two things the token sequence conflates:

* **positional identity** -- the angles a document's tokens carry, which
  is what `position_ids` sets and what this module makes continuous;
* **sequence location** -- where the tokens physically are, which fixes
  what can attend to what through the causal mask, and stays discrete.

`reordered_position_ids` moves the first and holds the second. The
reverse is *not* available here: permuting the tokens while handing each
document back its original positions makes `position_ids` non-monotonic
against the sequence. That is a coherence violation rather than a
visibility-only intervention -- it is very costly and tracks nothing --
so isolating visibility needs an attention-mask intervention instead.

Two measured caveats on reading any of this.

Positions permuted while the tokens stay put are also non-monotonic
against the sequence, so a position-only reorder carries an additive
incoherence cost on top of the reordering effect -- it over-recovers the
magnitude. Rank agreement across permutations is the statistic that
survives an additive cost; absolute magnitudes are not.

And "continuous" is not "smooth everywhere". Displacing one document
further than its own span length drives its positions into its
neighbour's block, which is incoherence rather than movement: the metric
falls sharply within the first span length and then plateaus, so a
derivative taken past that point is not measuring displacement.
Single-document offsets are a local sensitivity; only
`reordered_position_ids` is a coherent reorder.

Only meaningful on a rotary model. Pythia, Llama and Qwen are; a model
with learned absolute position embeddings looks up `position_ids` in a
table and a fractional index is not defined there, so `requires_rotary`
refuses rather than silently rounding.
"""

from typing import Callable, List, Optional, Sequence

import torch

from mechir.rag.context import Context
from mechir.rag.metrics import answer_logprob


def requires_rotary(reader) -> None:
    """Refuse a model whose positions are table lookups.

    A fractional `position_ids` is only meaningful where positions become
    an angle. Where they index an embedding table, passing 2.5 either
    raises or silently floors, and silently flooring would make every
    result here a measurement of rounding.
    """
    rotary = getattr(reader.cfg, "positional_embedding_type", None)
    if rotary is not None and "rotary" not in str(rotary):
        raise ValueError(
            f"soft order needs rotary positions; this model uses {rotary!r}. "
            "A fractional position_ids is undefined for a learned "
            "absolute embedding."
        )


def document_position_ids(
    context: Context,
    offsets: Sequence[float] | torch.Tensor,
    device=None,
) -> torch.Tensor:
    """`position_ids` with each document displaced by a real offset.

    `offsets` is ordered to match `context.spans`. Everything outside a
    document span -- the question, the template, the answer -- keeps its
    own position, so a displaced document moves relative to the question
    rather than dragging it along.
    """
    base = torch.arange(context.length, dtype=torch.float32)
    if device is not None:
        base = base.to(device)
    if not isinstance(offsets, torch.Tensor):
        offsets = torch.tensor(list(offsets), dtype=torch.float32, device=base.device)
    if len(offsets) != len(context.spans):
        raise ValueError(f"expected {len(context.spans)} offsets, got {len(offsets)}")

    # Built by addition rather than in-place writes so the result stays
    # on the autograd graph when `offsets` is a leaf.
    displacement = torch.zeros_like(base)
    for span, offset in zip(context.spans, offsets, strict=True):
        mask = torch.zeros_like(base)
        mask[span.start : span.end] = 1.0
        displacement = displacement + mask * offset
    return (base + displacement).unsqueeze(0)


def permutation_offsets(context: Context, target: Sequence[int]) -> List[float]:
    """Offsets that give each document the start of another slot.

    Only a permutation when the spans are the same length. With unequal
    lengths a document moved into a shorter slot *overlaps* its
    neighbour's position range, and two documents claiming the same
    angles is positional incoherence rather than reordering. Prefer
    `reordered_position_ids`, which relays the blocks and is exact for
    any lengths. Kept for the local-displacement case, where a single
    document moves and nothing is claimed about permutations.
    """
    spans = list(context.spans)
    if len(target) != len(spans):
        raise ValueError(f"expected {len(spans)} targets, got {len(target)}")
    by_rank = {span.rank: span for span in spans}
    return [float(by_rank[target[i]].start - spans[i].start) for i in range(len(spans))]


def reordered_position_ids(
    context: Context,
    order: Sequence[int],
    device=None,
) -> torch.Tensor:
    """`position_ids` that read as though the documents were laid out in `order`.

    `order` is a sequence of ranks. Each document keeps its own length and
    receives the contiguous position block it would have occupied had the
    context been assembled in that order, so the mapping is a bijection
    onto the same positions whatever the span lengths -- unlike
    `permutation_offsets`, which only permutes cleanly when they match.

    This is the intervention that separates positional identity from
    sequence location: the tokens do not move, so what can attend to what
    is unchanged, while every angle is the one the target layout would
    have given it.
    """
    spans = sorted(context.spans, key=lambda span: span.start)
    if sorted(order) != sorted(span.rank for span in spans):
        raise ValueError(f"{order!r} is not a permutation of the document ranks")
    length = {span.rank: span.end - span.start for span in spans}

    cursor = spans[0].start
    block_start = {}
    for rank in order:
        block_start[rank] = cursor
        cursor += length[rank]

    positions = torch.arange(context.length, dtype=torch.float32)
    if device is not None:
        positions = positions.to(device)
    for span in spans:
        positions[span.start : span.end] = torch.arange(
            length[span.rank], dtype=torch.float32, device=positions.device
        ) + float(block_start[span.rank])
    return positions.unsqueeze(0)


def equal_length_spans(context: Context) -> bool:
    """Whether every document occupies the same number of tokens.

    Position remapping is only a true permutation when they do.
    """
    lengths = {span.end - span.start for span in context.spans}
    return len(lengths) <= 1


@torch.no_grad()
def ordered_metric(
    reader,
    context: Context,
    offsets: Sequence[float],
    metric: Callable[..., torch.Tensor] = answer_logprob,
) -> float:
    """The reader metric with the documents positionally displaced."""
    requires_rotary(reader)
    position_ids = document_position_ids(
        context, offsets, device=context.input_ids.device
    )
    return float(metric(reader, context, position_ids=position_ids))


@torch.no_grad()
def order_gradients(
    reader,
    context: Context,
    metric: Callable[..., torch.Tensor] = answer_logprob,
    offsets: Optional[Sequence[float]] = None,
    step: float = 0.5,
) -> torch.Tensor:
    """`d(reader metric) / d(position offset)`, one entry per document.

    The order counterpart to `soft_boundary.document_gradients`, which
    differentiates the *inclusion* gate and so says nothing about where an
    included document sits. A positive entry means the answer improves as
    that document moves later in the context. Defined on every query,
    including the ~40% where no ranker head flips a rank and the hard
    boundary reports exact zeros.

    Central differences rather than autograd, because autograd cannot
    reach `position_ids`: transformers decorates
    `GPTNeoXRotaryEmbedding.forward` with `@torch.no_grad()`, so the
    forward value responds to a fractional position while the graph is
    cut, and `torch.autograd.grad` raises that the tensor was unused.
    Differences are defensible only locally: the metric is smooth in the
    offset within a span length and not beyond it, where the document's
    positions collide with its neighbour's. Keep `step` well under the
    shortest span.

    Costs 2k reader passes. `step` is in position units; too small and
    float noise dominates, too large and it stops being a derivative.
    """
    requires_rotary(reader)
    start = [0.0] * len(context.spans) if offsets is None else list(offsets)
    gradient = torch.zeros(len(start), dtype=torch.float32)
    for i in range(len(start)):
        forward, backward = list(start), list(start)
        forward[i] += step
        backward[i] -= step
        high = float(
            metric(
                reader,
                context,
                position_ids=document_position_ids(
                    context, forward, device=context.input_ids.device
                ),
            )
        )
        low = float(
            metric(
                reader,
                context,
                position_ids=document_position_ids(
                    context, backward, device=context.input_ids.device
                ),
            )
        )
        gradient[i] = (high - low) / (2 * step)
    return gradient


__all__ = [
    "document_position_ids",
    "reordered_position_ids",
    "equal_length_spans",
    "order_gradients",
    "ordered_metric",
    "permutation_offsets",
    "requires_rotary",
]

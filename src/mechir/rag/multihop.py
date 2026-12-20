"""Does the reader actually chain across hops, or shortcut?

Leave-one-out necessity treats each retrieved document on its own, which is
the wrong unit for a multi-hop question. A two-hop HotpotQA question has two
supporting paragraphs and is supposed to need *both*: one names the bridge
entity, the other says something about it. But a reader can reach the right
answer three different ways, and leave-one-out cannot tell them apart:

* **Chaining.** It genuinely composes the two. Removing either one breaks the
  chain, so each is individually necessary and removing both is worse than
  the sum of the two individual losses.
* **Shortcutting.** One paragraph alone leaks enough to answer -- the answer
  string appears in it, or the reader's own weights fill the gap. Removing
  either alone costs little; the two are redundant.
* **Additive evidence.** The two contribute independently, neither composing
  nor substituting.

The quantity that separates these is the **interaction**: how far the joint
effect departs from the sum of the marginal effects.

    interaction = joint - sum(marginals)

* ``interaction > 0`` -- super-additive. Removing both hurts *more* than the
  two individual losses add up to, which is what a conjunction looks like:
  neither paragraph is worth much once the other is gone. This is chaining.
* ``interaction < 0`` -- sub-additive. Removing both hurts *less* than the
  sum, which means the marginals were each over-counting a loss the other
  would have covered. This is redundancy, i.e. a shortcut.
* ``interaction ~ 0`` -- additive, independent contributions.

Note the asymmetry in what is cheap to establish. A large positive
interaction is good evidence of composition. A near-zero marginal pair with a
large joint is the signature of a dataset artefact rather than reasoning, and
is worth knowing about before reporting any multi-hop result.

Nothing here needs a new hook: ``ablation.ablated_metric`` already ablates an
arbitrary *set* of document spans, which is exactly the primitive an
interaction term is built from. What was missing was asking the question.

No published method does this, as far as a survey of the RAG
interpretability literature could establish -- work on multi-hop RAG either
ablates pipeline-level components around a black-box reader or measures
single-document attribution. So treat the thresholds in
:func:`classify_interaction` as a reporting convenience rather than
something calibrated against a reference.
"""

from itertools import combinations
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch

from .ablation import ablated_metric
from .context import Context
from .metrics import answer_logprob

#: Interaction magnitudes below this read as additive. In nats, on the same
#: scale as `answer_logprob`, and deliberately not tuned: it is a reporting
#: threshold, not a result. Report the interaction itself.
ADDITIVE_TOLERANCE = 0.5

#: Above this many hops, the full subset lattice is refused rather than
#: silently costing 2**n forward passes.
MAX_LATTICE_HOPS = 4


@torch.no_grad()
def hop_effects(
    reader,
    context: Context,
    ranks: Sequence[int],
    metric: Callable[..., torch.Tensor] = answer_logprob,
    ablate: Optional[Callable[..., float]] = None,
) -> Dict[str, object]:
    """Decompose the effect of a set of documents into marginals and joint.

    ``ablate(reader, context, ranks, metric=metric)`` removes a set of
    documents and returns the metric. It defaults to attention masking,
    which breaks down on larger readers: ablating documents the answer
    does not depend on still moves it, so every quantity this function
    returns is a difference against a broken control. Pass a
    resample-based ablation for larger readers, and run the distractor
    control before believing anything.
    """
    ablate = ablate or ablated_metric
    ranks = list(dict.fromkeys(ranks))
    if len(ranks) < 2:
        raise ValueError(
            "hop_effects needs at least two ranks; for a single document use "
            "ablation.document_necessity"
        )
    _check_ranks(context, ranks)

    full = float(metric(reader, context))
    marginals = {
        rank: full - ablate(reader, context, [rank], metric=metric) for rank in ranks
    }
    joint = full - ablate(reader, context, ranks, metric=metric)
    sum_marginals = sum(marginals.values())

    return {
        "full": full,
        "marginals": marginals,
        "joint": joint,
        "sum_marginals": sum_marginals,
        "interaction": joint - sum_marginals,
    }


def classify_interaction(
    effects: Dict[str, object],
    tolerance: float = ADDITIVE_TOLERANCE,
) -> str:
    """Name the pattern in a :func:`hop_effects` result.

    Returns ``"chaining"`` for a super-additive interaction, ``"redundant"``
    for sub-additive, and ``"additive"`` when it is within ``tolerance`` of
    zero.

    A label is lossy on purpose -- it exists so a sweep over questions can be
    counted. The interaction value is the result; this is a bucket for it.
    """
    interaction = float(effects["interaction"])
    if interaction > tolerance:
        return "chaining"
    if interaction < -tolerance:
        return "redundant"
    return "additive"


@torch.no_grad()
def subset_effects(
    reader,
    context: Context,
    ranks: Sequence[int],
    metric: Callable[..., torch.Tensor] = answer_logprob,
) -> Dict[Tuple[int, ...], float]:
    """The metric for every subset of ``ranks`` being ablated.

    The full lattice, which is what a complete interaction decomposition
    needs beyond two hops: with three or more documents a single
    ``joint - sum(marginals)`` term folds together pairwise and higher-order
    structure that may point in opposite directions.

    Costs ``2 ** len(ranks)`` forward passes and refuses above
    :data:`MAX_LATTICE_HOPS` rather than quietly taking a long time. Keys are
    sorted tuples of ablated ranks; the empty tuple is the unablated metric.
    """
    ranks = sorted(dict.fromkeys(ranks))
    if len(ranks) > MAX_LATTICE_HOPS:
        raise ValueError(
            f"subset_effects over {len(ranks)} ranks would need "
            f"{2 ** len(ranks)} forward passes; the limit is "
            f"{MAX_LATTICE_HOPS}. Use hop_effects for the single "
            "joint-versus-marginals term instead."
        )
    _check_ranks(context, ranks)

    effects: Dict[Tuple[int, ...], float] = {}
    for size in range(len(ranks) + 1):
        for subset in combinations(ranks, size):
            effects[subset] = ablated_metric(
                reader, context, list(subset), metric=metric
            )
    return effects


def _check_ranks(context: Context, ranks: Sequence[int]) -> None:
    """Fail clearly when a rank does not name a document in ``context``."""
    available = {span.rank for span in context.spans}
    missing = [rank for rank in ranks if rank not in available]
    if missing:
        raise ValueError(
            f"ranks {missing} are not in this context, which has {sorted(available)}"
        )


@torch.no_grad()
def generate_chain(
    reader,
    context: Context,
    turns: int,
    max_new_tokens: int = 16,
    fwd_hooks=None,
    **kwargs,
) -> List["object"]:
    """Generate several hooked turns in sequence, each seeing the last.

    The multi-step counterpart of
    :func:`~mechir.rag.rollout.generate_turn`, and the reason it is a
    thin wrapper rather than a redesign: ``generate_turn`` keeps no KV cache,
    so every turn re-runs the whole prefix and a patch applied at any step is
    never mixed with clean cached state from an earlier one. The property
    that makes a single turn's patch interpretable is the same property that
    makes a chain of them interpretable.

    ``fwd_hooks`` are installed on *every* forward of *every* turn, which is
    what makes the chain comparable to an unhooked chain. That is also the
    limitation worth stating: this applies one fixed intervention throughout.
    Patching a specific step, or patching step n with activations sourced
    from step m, needs a per-step hook schedule this does not express.

    No tool execution, no retrieval, no stopping rule beyond ``turns`` and
    the per-turn ``max_new_tokens``. Composition stays with the caller.
    """
    # Imported here rather than at module scope: `rollout` imports from
    # `context`, and a top-level import both ways would be a cycle.
    from .rollout import generate_turn

    if turns < 1:
        raise ValueError(f"turns must be at least 1, got {turns}")

    produced: List[object] = []
    current = context
    for _ in range(turns):
        turn = generate_turn(
            reader,
            current,
            max_new_tokens=max_new_tokens,
            fwd_hooks=fwd_hooks,
            **kwargs,
        )
        produced.append(turn)
        if len(turn.span) == 0:
            break
        current = _extend(current, turn)
    return produced


def _extend(context: Context, turn) -> Context:
    """``context`` with ``turn``'s tokens appended and no answer marked.

    Deliberately not ``Turn.as_context()``: that marks the generated region
    as the answer so the reader metrics score it, which is the right thing
    for measuring a turn and the wrong thing for continuing from one --
    ``generate_turn`` refuses a context that carries an answer, because an
    answer means teacher forcing.
    """
    return Context(
        input_ids=turn.input_ids,
        spans=list(context.spans),
        answer_start=None,
        text=context.text + turn.text,
    )


__all__ = [
    "ADDITIVE_TOLERANCE",
    "MAX_LATTICE_HOPS",
    "classify_interaction",
    "generate_chain",
    "hop_effects",
    "subset_effects",
]

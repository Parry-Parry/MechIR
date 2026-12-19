"""Mechanistic interpretability for retrieval-augmented pipelines.

Holds a ranker and a reader with hooks on both sides, so an intervention on
one can be measured on the other -- the metric is read off the reader's
generation rather than the ranker's score.

Optional. Install the benchmark loaders it is usually driven from with:

    pip install "mechir[rag]"

Research code rather than settled library surface: the API will change.

Read the docstrings before trusting a number out of this module. Several
of these measures have a failure mode that returns a plausible value
rather than an error -- a metric that is piecewise constant in its input,
an ablation whose effect is about the slot rather than the content, a
gate that does not interpolate between its own limits -- and each is
documented where it lives.
"""

from .ablation import (
    ablated_metric,
    causal_groundedness,
    document_necessity,
    document_sufficiency,
    make_resample_ablation,
    resample_metric,
    resample_necessity,
)
from .boundary import (
    HardPermutation,
    PermutationOp,
    Selection,
    demote,
    identity,
    promote,
    reverse,
    shuffle,
    swap,
)
from .context import Context, ContextBuilder, DocumentSpan, Span, TokenSpan
from .metrics import (
    answer_free_divergence,
    answer_logprob,
    attention_to_documents,
    differentiable_answer_logprob,
    groundedness,
    next_token_distribution,
)
from .multihop import (
    classify_interaction,
    generate_chain,
    hop_effects,
    subset_effects,
)
from .pipeline import Pipeline, PipelineRun
from .reader import load_reader
from .rollout import Turn, generate_turn
from .soft_boundary import (
    document_gradients,
    gated_metric,
    soft_topk_gates,
)
from .soft_order import (
    document_position_ids,
    equal_length_spans,
    order_gradients,
    ordered_metric,
    permutation_offsets,
    reordered_position_ids,
    requires_rotary,
)

__all__ = [
    "load_reader",
    "document_position_ids",
    "equal_length_spans",
    "order_gradients",
    "ordered_metric",
    "permutation_offsets",
    "reordered_position_ids",
    "requires_rotary",
    "Pipeline",
    "PipelineRun",
    "HardPermutation",
    "Selection",
    "PermutationOp",
    "identity",
    "swap",
    "reverse",
    "demote",
    "promote",
    "shuffle",
    "Context",
    "ContextBuilder",
    "DocumentSpan",
    "Span",
    "TokenSpan",
    "Turn",
    "generate_turn",
    "generate_chain",
    "hop_effects",
    "subset_effects",
    "classify_interaction",
    "answer_free_divergence",
    "answer_logprob",
    "differentiable_answer_logprob",
    "document_gradients",
    "gated_metric",
    "soft_topk_gates",
    "attention_to_documents",
    "groundedness",
    "next_token_distribution",
    "ablated_metric",
    "causal_groundedness",
    "document_necessity",
    "document_sufficiency",
    "make_resample_ablation",
    "resample_metric",
    "resample_necessity",
]

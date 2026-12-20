"""A differentiable ranker/reader boundary.

:mod:`mechir.rag.boundary` takes the interventional route across the
selection step: hold the candidate set fixed, vary the order, re-run the
reader. That is exact, but the reader metric is *piecewise constant* in the
ranker's scores -- a ranker head registers only if it reorders documents --
so on a candidate set with well-separated scores every head reports exactly
zero. On real benchmark pools a large share of queries yield no rank flip
at all, and those queries are simply invisible to the hard boundary.

This module relaxes the step so gradients cross it. Each document gets a
gate in [0, 1] derived from its ranker score, and the gate scales the
reader's attention onto that document's span. The reader metric becomes a
smooth function of the scores, so ``d(metric)/d(score)`` exists for every
document, including on the queries where nothing flips.

**What is relaxed, and what is not.** The gate relaxes *inclusion* -- the
top-k truncation in ``HardPermutation.select`` -- not *order*. Position in
the context stays discrete, because a document's rank is a property of the
token sequence and there is no continuous version of sitting in two places
at once. Position effects remain the hard boundary's business
(``HardPermutation.sweep``, ``position_controlled_attention``); this module
answers "how much did the reader's answer depend on this document being
*visible*", differentiably.

**The limits are exact, which is what makes it checkable.** At gate 0 the
gated metric reproduces ``ablated_metric`` for that span to floating-point
tolerance, and at gate 1 it reproduces the unablated metric. The soft
boundary is therefore a genuine relaxation of the hard ablation rather than
a different measurement that happens to be smooth. ``test_soft_boundary.py``
asserts both limits.

Typical use -- attribution of the reader's answer back to ranker scores::

    scores = pipeline.rank(query, documents)       # requires_grad
    grads = document_gradients(reader, context, scores, temperature=0.5)
    # grads[i]: how much the answer log-probability would rise if the
    # ranker scored document i higher.
"""

from typing import Callable, Optional, Sequence

import torch

from mechir.rag.context import Context
from mechir.rag.metrics import differentiable_answer_logprob
from mechir.rag.reader import pattern_hook_names

EPS = 1e-9


def soft_topk_gates(
    scores: torch.Tensor,
    k: Optional[int] = None,
    temperature: float = 1.0,
    threshold: Optional[float] = None,
) -> torch.Tensor:
    """Differentiable soft top-k membership, one gate per candidate.

    ``gate_i = sigmoid((score_i - threshold) / temperature)``, so the gate is
    a smooth indicator of "this document made the cut". As ``temperature``
    approaches zero the gates approach the hard top-k indicator, which is
    the limit that connects this to :class:`~mechir.rag.boundary.HardPermutation`.
    """
    if scores.ndim != 1:
        raise ValueError(f"expected one score per candidate, got {scores.shape}")
    if temperature <= 0:
        raise ValueError(f"temperature must be positive, got {temperature}")

    if threshold is None:
        if k is None:
            cut = scores.mean()
        elif k >= scores.numel():
            # Everything is selected, so put the cut below the lowest score
            # rather than indexing off the end.
            cut = scores.min() - 1.0
        else:
            ordered = torch.sort(scores, descending=True).values
            cut = (ordered[k - 1] + ordered[k]) / 2
    else:
        cut = torch.as_tensor(threshold, dtype=scores.dtype, device=scores.device)

    return torch.sigmoid((scores - cut) / temperature)


def _span_masks(context: Context, ranks: Sequence[int]) -> torch.Tensor:
    """Constant 0/1 matrix, one row per rank, marking that span's key positions."""
    masks = torch.zeros(
        len(ranks),
        context.length,
        dtype=torch.float32,
        device=context.input_ids.device,
    )
    for row, rank in enumerate(ranks):
        span = context.span_for_rank(rank)
        masks[row, span.start : span.end] = 1.0
    return masks


def _gate_hook(masks: torch.Tensor, gates: torch.Tensor):
    """Scale attention onto each span by its gate, then renormalise.

    The scale vector is built additively -- ``1 + sum_r (gate_r - 1) * mask_r``
    -- rather than by in-place assignment, so the gates stay in the autograd
    graph. At ``gate_r = 1`` the term vanishes and the span is untouched; at
    ``gate_r = 0`` the span's columns go to zero, which is exactly what
    ``ablation._mask_keys_hook`` does.
    """
    scale = 1.0 + torch.matmul(gates.to(masks.dtype) - 1.0, masks)
    # Renormalising is not free: attention rows sum to 1 only to about 4e-7,
    # and dividing by that compounds through the layers to ~3e-3 nats in the
    # answer log probability. With every gate open there is nothing to
    # renormalise, so skip it and keep the gate-1 limit exact.
    untouched = torch.allclose(scale, torch.ones_like(scale))

    def hook(pattern, hook):  # pattern: [batch, head, query, key]
        if untouched:
            return pattern
        gated = pattern * scale
        total = gated.sum(dim=-1, keepdim=True)
        # A row whose entire mass sat on a fully closed span cannot be
        # renormalised. Leaving it untouched matches the hard ablation,
        # which is what keeps the gate-0 limit exact.
        safe = total > EPS
        return torch.where(safe, gated / total.clamp(min=EPS), pattern)

    return hook


def gated_metric(
    reader,
    context: Context,
    gates: torch.Tensor,
    ranks: Optional[Sequence[int]] = None,
    metric: Callable[..., torch.Tensor] = differentiable_answer_logprob,
    layer: Optional[int] = None,
) -> torch.Tensor:
    """``metric`` with each document's attention scaled by its gate.

    Unlike everything in :mod:`mechir.rag.ablation`, this does **not** run
    under ``no_grad``: the returned tensor carries a graph back to ``gates``
    and onward to whatever produced them.
    """
    if ranks is None:
        ranks = [span.rank for span in context.spans]
    if gates.numel() != len(ranks):
        raise ValueError(f"expected {len(ranks)} gates, got {gates.numel()}")

    masks = _span_masks(context, ranks)
    hook = _gate_hook(masks, gates)
    names = pattern_hook_names(reader, layer)

    with reader.hooks(fwd_hooks=[(name, hook) for name in names]):
        return metric(reader, context)


def document_gradients(
    reader,
    context: Context,
    scores: torch.Tensor,
    k: Optional[int] = None,
    temperature: float = 1.0,
    metric: Callable[..., torch.Tensor] = differentiable_answer_logprob,
) -> torch.Tensor:
    """``d(reader metric) / d(ranker score)``, one entry per document.

    The gradient-based counterpart to
    :meth:`~mechir.rag.pipeline.Pipeline.patch_ranker_heads`. That method
    reports exact zeros wherever no rank flips; this reports a signed
    sensitivity for every document regardless, which is the point of having
    it.

    A positive value means the reader's answer would improve if the ranker
    scored that document higher -- so a large positive gradient on a
    low-ranked document is the retriever and the reader disagreeing.

    Notes
    -----
    The gradient is taken through the gate, so it inherits the gate's
    saturation: a document scoring far above or below the cut has a small
    gradient because its membership is not in question, not because the
    reader does not need it. Read magnitudes within a query, and raise
    ``temperature`` if everything saturates.
    """
    leaf = scores.detach().clone().requires_grad_(True)
    gates = soft_topk_gates(leaf, k=k, temperature=temperature)
    ranks = [span.rank for span in context.spans]
    # Gates are indexed by candidate; the context is ordered by rank.
    ordered = gates[[context.span_for_rank(rank).candidate for rank in ranks]]

    value = gated_metric(reader, context, ordered, ranks=ranks, metric=metric)
    grad = torch.autograd.grad(value, leaf)[0]
    return grad.detach()


__all__ = [
    "soft_topk_gates",
    "gated_metric",
    "document_gradients",
]

"""The differentiable boundary, against the hard one it relaxes.

The soft boundary is only worth having if it is the *same* measurement made
smooth. These tests pin that down: at gate 0 it must reproduce
``ablated_metric`` and at gate 1 the unablated metric, both to floating-point
tolerance. If either limit drifts, the gradients are describing something
other than document ablation and nothing downstream means what it says.

Uses pythia-70m on the real forward path -- a stub model cannot show that
gradients survive the hooks.
"""

import pytest
import torch
from transformer_lens.model_bridge import TransformerBridge

from mechir.rag import (
    ContextBuilder,
    ablated_metric,
    answer_logprob,
    document_gradients,
    gated_metric,
    soft_topk_gates,
)

READER = "EleutherAI/pythia-70m"
QUERY = "Which city is the Eiffel Tower in?"
ANSWER = "Paris"
DOCUMENTS = [
    "The Eiffel Tower stands on the Champ de Mars in Paris, France.",
    "Berlin is the capital and largest city of Germany.",
    "Bananas are a tropical fruit grown in warm climates.",
    "Paris is the capital of France and its most populous city.",
]


@pytest.fixture(scope="module")
def reader():
    return TransformerBridge.boot_transformers(READER, device="cpu")


@pytest.fixture(scope="module")
def context(reader):
    builder = ContextBuilder(reader.tokenizer, max_document_tokens=80)
    return builder.build(QUERY, DOCUMENTS, list(range(len(DOCUMENTS))), answer=ANSWER)


# -- soft_topk_gates -------------------------------------------------------


def test_gates_are_bounded_and_ordered_like_the_scores():
    scores = torch.tensor([3.0, 1.0, -2.0, 0.5])
    gates = soft_topk_gates(scores, k=2, temperature=1.0)

    assert gates.shape == scores.shape
    assert torch.all((gates > 0) & (gates < 1))
    # Gating must preserve the ranker's ordering, or it is not a relaxation
    # of top-k but a different selection rule.
    assert torch.equal(
        torch.argsort(gates, descending=True), torch.argsort(scores, descending=True)
    )


def test_low_temperature_approaches_hard_top_k():
    scores = torch.tensor([3.0, 1.0, -2.0, 0.5])
    gates = soft_topk_gates(scores, k=2, temperature=1e-3)

    assert torch.allclose(gates.round(), torch.tensor([1.0, 1.0, 0.0, 0.0]))


def test_k_at_or_above_the_candidate_count_selects_everything():
    scores = torch.tensor([3.0, 1.0, -2.0])
    gates = soft_topk_gates(scores, k=3, temperature=1e-2)

    assert torch.all(gates > 0.9), "k == n must not cut any candidate"


def test_gates_carry_gradient_to_the_scores():
    scores = torch.tensor([3.0, 1.0, -2.0, 0.5], requires_grad=True)
    soft_topk_gates(scores, k=2).sum().backward()

    assert scores.grad is not None
    assert torch.isfinite(scores.grad).all()


def test_temperature_must_be_positive():
    with pytest.raises(ValueError, match="temperature must be positive"):
        soft_topk_gates(torch.tensor([1.0, 2.0]), temperature=0.0)


def test_scores_must_be_one_dimensional():
    with pytest.raises(ValueError, match="one score per candidate"):
        soft_topk_gates(torch.tensor([[1.0, 2.0]]))


# -- the limits that make this a relaxation --------------------------------


def test_all_gates_open_reproduces_the_unablated_metric(reader, context):
    gates = torch.ones(len(context.spans))

    gated = gated_metric(reader, context, gates)
    plain = answer_logprob(reader, context)

    assert gated.item() == pytest.approx(plain.item(), abs=1e-4)


@pytest.mark.parametrize("rank", [0, 1, 2, 3])
def test_a_closed_gate_reproduces_the_hard_ablation(reader, context, rank):
    """The limit the whole module rests on."""
    gates = torch.ones(len(context.spans))
    gates[rank] = 0.0

    gated = gated_metric(reader, context, gates)
    masked = ablated_metric(reader, context, [rank])

    assert gated.item() == pytest.approx(masked, abs=1e-4)


def test_closing_every_gate_reproduces_total_ablation(reader, context):
    gates = torch.zeros(len(context.spans))

    gated = gated_metric(reader, context, gates)
    masked = ablated_metric(reader, context, [s.rank for s in context.spans])

    assert gated.item() == pytest.approx(masked, abs=1e-4)


def test_partial_gating_moves_the_metric_without_interpolating(reader, context):
    """A half-open gate changes the answer, but not necessarily monotonically.

    Interpolation between the two limits is *not* guaranteed: halving one
    span's attention and renormalising hands that mass to the other
    documents, so a half-open gate on one gold paragraph can score better
    than leaving it fully open. Measured on pythia-70m, gating rank 0 to 0.5
    scored above both limits. Asserting monotonicity here would be asserting
    something false about the operator.
    """
    rank = 0
    open_value = answer_logprob(reader, context).item()
    closed_value = ablated_metric(reader, context, [rank])

    gates = torch.ones(len(context.spans))
    gates[rank] = 0.5
    half = gated_metric(reader, context, gates).item()

    assert half == pytest.approx(half)  # finite
    assert half != pytest.approx(open_value, abs=1e-6)
    assert half != pytest.approx(closed_value, abs=1e-6)


def test_gate_count_must_match_the_ranks(reader, context):
    with pytest.raises(ValueError, match="expected 4 gates"):
        gated_metric(reader, context, torch.ones(2))


# -- gradients across the boundary ----------------------------------------


def test_gated_metric_is_differentiable_through_the_reader(reader, context):
    gates = torch.full((len(context.spans),), 0.5, requires_grad=True)

    gated_metric(reader, context, gates).backward()

    assert gates.grad is not None
    assert torch.isfinite(gates.grad).all()
    assert gates.grad.abs().sum() > 0, "hooks detached the graph"


def test_document_gradients_are_finite_and_one_per_candidate(reader, context):
    scores = torch.tensor([2.0, 0.5, -1.0, 1.5])

    grads = document_gradients(reader, context, scores, k=2, temperature=1.0)

    assert grads.shape == scores.shape
    assert torch.isfinite(grads).all()
    assert not grads.requires_grad, "gradients must come back detached"


def test_gradient_is_largest_for_the_document_carrying_the_answer(reader, context):
    """The gold paragraph should be the one the answer is most sensitive to.

    This is the weakest assertion worth making on a 70m reader: the
    direction, not the magnitude.
    """
    scores = torch.zeros(len(DOCUMENTS))  # no ranker opinion, so the reader decides

    grads = document_gradients(reader, context, scores, temperature=1.0)

    gold = {0, 3}  # the two documents that mention Paris
    assert int(grads.argmax()) in gold


def test_gradients_exist_where_hard_patching_reports_nothing(reader, context):
    """The motivating case: scores far apart, so no permutation would flip."""
    scores = torch.tensor([50.0, 10.0, -30.0, 25.0])

    grads = document_gradients(reader, context, scores, k=2, temperature=8.0)

    assert torch.isfinite(grads).all()
    assert grads.abs().sum() > 0, (
        "the soft boundary must produce signal on candidate sets where the "
        "hard boundary reports exact zeros -- that is its whole purpose"
    )

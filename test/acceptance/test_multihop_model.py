"""Multi-hop interaction decomposition against a real reader.

The guards and the classification thresholds are pinned without a model in
test/unit/test_multihop.py. What needs a real reader is whether the
arithmetic the decomposition rests on holds once the numbers come from
forward passes: that ablating nothing reproduces the unablated metric, that
the lattice agrees with the marginals computed separately, and that the
interaction really is the joint minus the summed marginals for any pair.

What this file deliberately does **not** test is whether the sign of the
interaction means what the module says it means. TinyStories-1M cannot
support that claim -- see the measured numbers in the comment block below --
and a test that asserts it here would pass for the wrong reason. That claim
belongs to an analysis script, with a capable reader,
many questions and a distractor control.

TinyStories-1M is a genuine autoregressive checkpoint small enough (8
layers, d_model 64) to run a whole subset lattice in under a second.
"""

import pytest
import torch
from transformer_lens.model_bridge import TransformerBridge

from mechir.rag import (
    ContextBuilder,
    classify_interaction,
    document_necessity,
    generate_chain,
    hop_effects,
    subset_effects,
)
from mechir.rag.ablation import ablated_metric
from mechir.rag.metrics import answer_logprob

READER = "EleutherAI/pythia-70m"

QUERY = "where was the director of the film born"
# A two-hop shape: the first names the bridge entity, the second says the
# thing being asked about it. Neither alone states the answer.
HOP_DOCS = [
    "The film Blue Harbour was directed by Anna Reed.",
    "Anna Reed was born in Lisbon.",
    "Bananas grow in warm climates.",
]
ANSWER = " Lisbon"


@pytest.fixture(scope="module")
def reader():
    return TransformerBridge.boot_transformers(READER, device="cpu")


@pytest.fixture(scope="module")
def builder(reader):
    return ContextBuilder(reader.tokenizer, max_document_tokens=32)


@pytest.fixture
def hop_context(builder):
    return builder.build(QUERY, HOP_DOCS, [0, 1, 2], answer=ANSWER)


# -- the arithmetic the decomposition rests on -----------------------------


def test_ablating_nothing_reproduces_the_unablated_metric(reader, hop_context):
    """The control that makes every other number interpretable.

    If ablating the empty set perturbed the reader at all -- through hook
    installation, renormalisation, anything -- every effect below would
    carry that offset and the interaction would be measuring the harness.
    """
    direct = float(answer_logprob(reader, hop_context))
    through_ablation = ablated_metric(reader, hop_context, [], metric=answer_logprob)

    assert direct == pytest.approx(through_ablation, abs=1e-6)


def test_interaction_equals_joint_minus_summed_marginals(reader, hop_context):
    effects = hop_effects(reader, hop_context, [0, 1])

    expected = effects["joint"] - sum(effects["marginals"].values())
    assert effects["interaction"] == pytest.approx(expected, abs=1e-9)
    assert effects["sum_marginals"] == pytest.approx(
        sum(effects["marginals"].values()), abs=1e-9
    )


def test_marginals_agree_with_leave_one_out_necessity(reader, hop_context):
    """`hop_effects` must not be computing necessity differently.

    Two code paths producing the same quantity is exactly where a silent
    divergence lives, so they are compared directly rather than assumed
    equal because they look similar.
    """
    effects = hop_effects(reader, hop_context, [0, 1])
    necessity = document_necessity(reader, hop_context)

    for rank, value in effects["marginals"].items():
        assert value == pytest.approx(necessity[rank], abs=1e-6)


def test_the_lattice_contains_and_agrees_with_the_pairwise_terms(reader, hop_context):
    lattice = subset_effects(reader, hop_context, [0, 1])
    effects = hop_effects(reader, hop_context, [0, 1])

    # Keys are sorted tuples of the ablated ranks; the empty tuple is the
    # unablated metric.
    assert set(lattice) == {(), (0,), (1,), (0, 1)}
    assert lattice[()] == pytest.approx(effects["full"], abs=1e-6)

    for rank in (0, 1):
        marginal = lattice[()] - lattice[(rank,)]
        assert marginal == pytest.approx(effects["marginals"][rank], abs=1e-6)

    joint = lattice[()] - lattice[(0, 1)]
    assert joint == pytest.approx(effects["joint"], abs=1e-6)


def test_the_lattice_grows_as_two_to_the_n(reader, hop_context):
    assert len(subset_effects(reader, hop_context, [0, 1])) == 4
    assert len(subset_effects(reader, hop_context, [0, 1, 2])) == 8


# -- what this checkpoint can and cannot establish -------------------------
#
# Nothing below asserts a *semantic* direction, and that is deliberate.
# Measured on TinyStories-1M, every marginal here is negative -- removing
# any document, supporting or distracting, raises the answer logprob -- and
# the supporting pair interacts less than a distractor pair does:
#
#     two-hop   pair[0,1]  marginals -0.137 / -0.249  interaction -0.048
#     two-hop   pair[0,2]  marginals -0.137 / -0.146  interaction -0.356
#     redundant pair[0,1]  marginals -0.356 / -0.278  interaction -0.076
#
# A 1M-parameter story model has no question-answering ability, so this is
# the expected result and not a defect in the decomposition. It does mean a
# test asserting "redundant documents come out sub-additive" would pass here
# for the wrong reason: at this scale *everything* is sub-additive. Such a
# test looks like evidence and is not.
#
# Semantic claims about chaining therefore need a capable reader and many
# questions with confidence intervals, which is what
# the multi-hop analysis does -- including the
# distractor-pair control, for exactly the reason the numbers above show it
# is needed.


def test_every_pair_satisfies_the_interaction_identity(reader, hop_context):
    """The decomposition must be self-consistent for any pair, any sign.

    This is what is actually checkable on a checkpoint this small, and it is
    the part that would break if `hop_effects` mixed up which ablation fed
    which term.
    """
    for pair in ([0, 1], [0, 2], [1, 2]):
        effects = hop_effects(reader, hop_context, pair)
        joint_direct = effects["full"] - ablated_metric(
            reader, hop_context, pair, metric=answer_logprob
        )

        assert effects["joint"] == pytest.approx(joint_direct, abs=1e-6)
        assert effects["interaction"] == pytest.approx(
            effects["joint"] - effects["sum_marginals"], abs=1e-9
        )


def test_classification_follows_the_measured_interaction(reader, hop_context):
    """The label must be a function of the number, not of the inputs."""
    effects = hop_effects(reader, hop_context, [0, 1])
    label = classify_interaction(effects)

    interaction = effects["interaction"]
    expected = (
        "chaining"
        if interaction > 0.5
        else "redundant"
        if interaction < -0.5
        else "additive"
    )
    assert label == expected


# -- the multi-step chain --------------------------------------------------


def test_a_chain_produces_the_requested_number_of_turns(reader, builder):
    context = builder.build(QUERY, HOP_DOCS, [0, 1, 2])
    turns = generate_chain(reader, context, turns=3, max_new_tokens=4)

    assert len(turns) == 3


def test_each_turn_strictly_extends_the_previous_one(reader, builder):
    """Turn n+1 must see everything turn n produced.

    This is the whole content of "chain" as opposed to "three independent
    turns", and it is checked on the token ids rather than the text because
    a detokenise/retokenise round trip could hide a mismatch.
    """
    context = builder.build(QUERY, HOP_DOCS, [0, 1, 2])
    turns = generate_chain(reader, context, turns=3, max_new_tokens=4)

    for earlier, later in zip(turns, turns[1:], strict=False):
        assert later.input_ids.shape[1] > earlier.input_ids.shape[1]
        assert torch.equal(
            later.input_ids[0, : earlier.input_ids.shape[1]],
            earlier.input_ids[0],
        )
        # The next turn starts where the previous one finished.
        assert later.span.start == earlier.span.end


def test_the_original_document_spans_survive_the_whole_chain(reader, builder):
    """Spans must keep indexing the documents they describe.

    Each turn appends tokens after the prompt, so the document spans stay
    valid -- but only because the prompt remains a strict prefix. If that
    ever stopped holding, every attribution over a chain would be silently
    pointing at the wrong tokens.
    """
    context = builder.build(QUERY, HOP_DOCS, [0, 1, 2])
    turns = generate_chain(reader, context, turns=2, max_new_tokens=4)

    for turn in turns:
        assert list(turn.context.spans) == list(context.spans)
        for span in context.spans:
            assert torch.equal(
                turn.input_ids[0, span.start : span.end],
                context.input_ids[0, span.start : span.end],
            )


def test_a_hook_applies_to_every_turn_of_the_chain(reader, builder):
    """One fixed intervention, held across the whole chain.

    A hook that silently stopped applying after the first turn would make a
    chain-level causal comparison meaningless, and would look fine.
    """
    context = builder.build(QUERY, HOP_DOCS, [0, 1, 2])
    calls = []

    def counting_zero_hook(activation, hook):
        calls.append(activation.shape[1])
        return torch.zeros_like(activation)

    baseline = generate_chain(reader, context, turns=2, max_new_tokens=3)
    calls.clear()
    patched = generate_chain(
        reader,
        context,
        turns=2,
        max_new_tokens=3,
        fwd_hooks=[("blocks.0.hook_resid_post", counting_zero_hook)],
    )

    # One forward per generated token per turn, each over the full prefix.
    assert len(calls) >= 2, "the hook did not fire on both turns"
    assert calls == sorted(calls), (
        "sequence length did not grow monotonically, so some forward reused "
        "cached state instead of re-running the prefix"
    )
    assert patched[0].divergence(baseline[0]) is not None, (
        "zeroing the layer-0 residual stream did not change the first turn"
    )


def test_a_chain_of_one_matches_a_single_turn(reader, builder):
    """The degenerate case must not take a different code path."""
    from mechir.rag import generate_turn

    context = builder.build(QUERY, HOP_DOCS, [0, 1, 2])
    chained = generate_chain(reader, context, turns=1, max_new_tokens=5)
    single = generate_turn(reader, context, max_new_tokens=5)

    assert len(chained) == 1
    assert torch.equal(chained[0].generated_ids, single.generated_ids)


@pytest.mark.parametrize("turns", [0, -1])
def test_a_chain_needs_at_least_one_turn(reader, builder, turns):
    context = builder.build(QUERY, HOP_DOCS, [0, 1, 2])
    with pytest.raises(ValueError, match="at least 1"):
        generate_chain(reader, context, turns=turns)

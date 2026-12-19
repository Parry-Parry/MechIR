"""End-to-end integration over the Vaswani collection.

Exercises the whole stack on real IR data -- MechIRDataset, the collators,
the perturbation decorator, scoring and patching -- for every model class.
Nothing here mocks anything.

Vaswani is 11,429 documents of 1970s electrical-engineering abstracts with
uppercase queries, so it is badly out of domain for MS MARCO-trained
rankers. Assertions are therefore directional rather than absolute: a
judged-relevant document should outscore a random one on average, and for
most individual pairs. Measured separation at the time of writing:

    GTE-ModernBERT        mean_rel=+965.09 mean_rand=+793.50 wins  7/8
    GTE-reranker-ModernBERT mean_rel=+1.55 mean_rand=+0.70   wins  7/8
    GTE-ModernColBERT     mean_rel=+28.39  mean_rand=+28.21  wins  8/8
    BERT-base-dot-v5      mean_rel=+167.08 mean_rand=+162.14 wins  6/8
    MiniLM cross-encoder  mean_rel=-4.38   mean_rand=-10.45  wins 12/12
    MonoT5-small          mean_rel=-9.30   mean_rand=-11.08  wins  9/12
    Qwen3-Reranker-0.6B   mean_rel=-0.61   mean_rand=-3.11   wins  7/8
    ColBERTv2             mean_rel=+13.17  mean_rand=+9.41   wins  6/8
    SPLADE ensembledistil mean_rel=+8.19   mean_rand=+2.43   wins  8/8
    RankT5-base           mean_rel=-9.74   mean_rand=-11.71  wins  6/8

SPLADE separates widest, which is what a lexical collection should do to a
lexical scorer. ColBERTv2 and RankT5 are the narrowest at 6/8, only just
above the threshold below -- if either drops to 5/8 the cause is worth
finding rather than relaxing.

The ColBERT row is scored in the projected 128-dimensional space with the
query and document markers, query augmentation and punctuation exclusion
applied, which is what the checkpoint was trained for. Scoring the same
pairs in the raw 768-dimensional encoder space gives +19.07 / +16.79 and the
same 6/8: a bigger absolute number and a much narrower relative margin,
which is the shape you would expect from a space nobody trained MaxSim in.

No nDCG targets: they would be meaningless on this collection for these
models and would bake in a misleading baseline.

TAS-B, the bi-encoder used here until TransformerLens 4, is a DistilBERT model
and lives on the ``legacy/tl2`` branch.
"""

import os
import random

import pandas as pd
import pytest
import torch

from mechir import Cat, Dot, LateInteraction, MonoT5, Splade
from mechir.data import CatDataCollator, DotDataCollator, MechIRDataset
from mechir.perturb import perturbation
from mechir.rank_metrics import (
    PermutationParseError,
    get_rank_metric,
    parse_permutation,
)

DATASET = "vaswani"
# (checkpoint, pooling). A current ModernBERT model and a BERT one per family,
# because the two take different paths through the bridge.
BI_ENCODERS = [
    ("Alibaba-NLP/gte-modernbert-base", "cls"),
    ("sentence-transformers/msmarco-bert-base-dot-v5", "mean"),
]
CROSS_ENCODER = "cross-encoder/ms-marco-MiniLM-L-6-v2"
CROSS_ENCODERS = ["Alibaba-NLP/gte-reranker-modernbert-base", CROSS_ENCODER]
MONOT5 = "castorini/monot5-small-msmarco-10k"
SPLADE = "naver/splade-cocondenser-ensembledistil"
COLBERTS = ["lightonai/GTE-ModernColBERT-v1", "colbert-ir/colbertv2.0"]
RANKT5 = "Soyoung97/RankT5-base"
# Small enough that a rollout re-running the full prefix for every token is
# cheap. The rollout tests assert mechanics -- span bookkeeping, determinism,
# that a patch moves the turn -- not generation quality, which this model has
# none of on 1970s engineering abstracts.
READER = "roneneldan/TinyStories-1M"

N_QUERIES = 8
SEED = 0
# Fraction of pairs on which the relevant document must win. Set below 1.0
# because of the domain shift described above, above 0.5 so a coin flip fails.
MIN_PAIRWISE_WIN_RATE = 2 / 3

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def collection():
    """Judged-relevant and random (query, doc) pairs from Vaswani."""
    import ir_datasets

    dataset = ir_datasets.load(DATASET)
    queries = {q.query_id: q.text for q in dataset.queries_iter()}
    docs = {d.doc_id: d.text for d in dataset.docs_iter()}

    relevant = {}
    for qrel in dataset.qrels_iter():
        if qrel.relevance > 0:
            relevant.setdefault(qrel.query_id, []).append(qrel.doc_id)

    query_ids = sorted(relevant)[:N_QUERIES]
    rng = random.Random(SEED)
    doc_ids = sorted(docs)

    positive, negative = [], []
    for query_id in query_ids:
        positive.append((queries[query_id], docs[relevant[query_id][0]]))
        while True:
            candidate = rng.choice(doc_ids)
            if candidate not in relevant[query_id]:
                negative.append((queries[query_id], docs[candidate]))
                break

    return {
        "positive": positive,
        "negative": negative,
        "query_ids": query_ids,
        "relevant": relevant,
    }


def assert_separates(positive_scores, negative_scores):
    """Relevant documents must outscore random ones."""
    positive = torch.as_tensor(positive_scores, dtype=torch.float32)
    negative = torch.as_tensor(negative_scores, dtype=torch.float32)

    assert torch.isfinite(positive).all() and torch.isfinite(negative).all()
    assert positive.mean() > negative.mean(), (
        f"mean relevant {positive.mean():.4f} did not beat "
        f"mean random {negative.mean():.4f}"
    )

    win_rate = (positive > negative).float().mean().item()
    assert win_rate >= MIN_PAIRWISE_WIN_RATE, (
        f"relevant won only {win_rate:.0%} of pairs"
    )


# --------------------------------------------------------------------------
# Dot / bi-encoder
# --------------------------------------------------------------------------


@pytest.fixture(scope="module", params=BI_ENCODERS, ids=lambda p: p[0])
def bi_encoder(request):
    name, pooling = request.param
    return Dot(name, pooling_type=pooling)


def score_bi_encoder(model, pairs, doc_length=180):
    queries = model.tokenizer(
        [q for q, _ in pairs],
        return_tensors="pt",
        padding="max_length",
        max_length=32,
        truncation=True,
    )
    docs = model.tokenizer(
        [d for _, d in pairs],
        return_tensors="pt",
        padding="max_length",
        max_length=doc_length,
        truncation=True,
    )
    scores, _, _, _ = model.score(
        {"input_ids": queries.input_ids, "attention_mask": queries.attention_mask},
        {"input_ids": docs.input_ids, "attention_mask": docs.attention_mask},
    )
    return scores


def test_bi_encoder_separates_relevant_from_random(bi_encoder, collection):
    assert_separates(
        score_bi_encoder(bi_encoder, collection["positive"]),
        score_bi_encoder(bi_encoder, collection["negative"]),
    )


def test_bi_encoder_score_is_stable_across_padding(bi_encoder, collection):
    """Padding length must not change the ranking.

    Holds for both pooling modes now that mean pooling masks padding;
    test_pooling.py checks the invariance directly for each.
    """
    short = score_bi_encoder(bi_encoder, collection["positive"], doc_length=180)
    long = score_bi_encoder(bi_encoder, collection["positive"], doc_length=220)

    assert torch.equal(short.argsort(), long.argsort())


@pytest.mark.parametrize("patch_type", ["head_all", "head_by_pos"])
def test_bi_encoder_patching_runs_on_real_data(bi_encoder, collection, patch_type):
    pairs = collection["positive"][:2]
    queries = bi_encoder.tokenizer(
        [q for q, _ in pairs],
        return_tensors="pt",
        padding="max_length",
        max_length=16,
        truncation=True,
    )
    docs = bi_encoder.tokenizer(
        [d for _, d in pairs],
        return_tensors="pt",
        padding="max_length",
        max_length=24,
        truncation=True,
    )
    perturbed = bi_encoder.tokenizer(
        [f"{d} {q}" for q, d in pairs],
        return_tensors="pt",
        padding="max_length",
        max_length=24,
        truncation=True,
    )
    as_batch = lambda e: {  # noqa: E731
        "input_ids": e.input_ids,
        "attention_mask": e.attention_mask,
    }
    kwargs = {"layer_head_list": [(0, 0)]} if patch_type == "head_by_pos" else {}

    out, _ = bi_encoder.patch(
        as_batch(queries),
        as_batch(docs),
        as_batch(perturbed),
        patch_type=patch_type,
        **kwargs,
    )

    assert torch.isfinite(out).all()


# --------------------------------------------------------------------------
# Cat / cross-encoder
# --------------------------------------------------------------------------


@pytest.fixture(scope="module", params=CROSS_ENCODERS)
def cross_encoder(request):
    return Cat(request.param)


def score_cross_encoder(model, pairs, max_length=200):
    enc = model.tokenizer(
        [q for q, _ in pairs],
        [d for _, d in pairs],
        return_tensors="pt",
        padding="max_length",
        max_length=max_length,
        truncation=True,
    )
    scores, _ = model.score(dict(enc))
    return scores


def test_cross_encoder_separates_relevant_from_random(cross_encoder, collection):
    assert_separates(
        score_cross_encoder(cross_encoder, collection["positive"]),
        score_cross_encoder(cross_encoder, collection["negative"]),
    )


def test_cross_encoder_patching_runs_on_real_data(cross_encoder, collection):
    pairs = collection["positive"][:2]

    def batch(docs):
        enc = cross_encoder.tokenizer(
            [q for q, _ in pairs],
            docs,
            return_tensors="pt",
            padding="max_length",
            max_length=32,
            truncation=True,
        )
        return dict(enc)

    out, _ = cross_encoder.patch(
        batch([d for _, d in pairs]),
        batch([f"{d} extra" for _, d in pairs]),
        patch_type="head_all",
    )

    assert torch.isfinite(out).all()


# --------------------------------------------------------------------------
# MonoT5
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def monot5():
    return MonoT5(MONOT5)


def score_monot5(model, pairs):
    texts = [f"Query: {q} Document: {d} Relevant:" for q, d in pairs]
    enc = model.tokenizer(
        texts,
        return_tensors="pt",
        padding="max_length",
        max_length=200,
        truncation=True,
    )
    scores, _ = model.score(
        {"input_ids": enc.input_ids, "attention_mask": enc.attention_mask}
    )
    return scores


def test_monot5_separates_relevant_from_random(monot5, collection):
    assert_separates(
        score_monot5(monot5, collection["positive"]),
        score_monot5(monot5, collection["negative"]),
    )


def test_monot5_patching_works_on_real_data(monot5, collection):
    """Regression: the encoder-decoder hook-naming gap, on real data.

    `PatchedMixin` built `blocks.{layer}.…` names while `HookedEncoderDecoder`
    uses `encoder.{layer}.…` / `decoder.{layer}.…`, so every patching run
    raised `KeyError: 'blocks.0.hook_resid_pre'`. Hook naming is now an
    architecture-level strategy and MonoT5 selects the encoder stack.
    """
    query, document = collection["positive"][0]

    def encode(text):
        # Vaswani queries alone fill ~30 tokens, so a shorter window truncates
        # the document away entirely and the perturbation becomes a no-op.
        enc = monot5.tokenizer(
            [text],
            return_tensors="pt",
            padding="max_length",
            max_length=128,
            truncation=True,
        )
        return {"input_ids": enc.input_ids, "attention_mask": enc.attention_mask}

    # Inject the query at the head of the document, where it survives
    # truncation and moves the score.
    clean = encode(f"Query: {query} Document: {document} Relevant:")
    perturbed = encode(f"Query: {query} Document: {query} {document} Relevant:")
    assert not torch.allclose(monot5.score(clean)[0], monot5.score(perturbed)[0]), (
        "perturbation did not move the score, so there is nothing to patch"
    )

    result = monot5.patch(clean, perturbed, patch_type="head_all")

    assert result.shape == (monot5._model.cfg.n_layers, monot5._model.cfg.n_heads)
    assert torch.isfinite(result).all()
    # Shapes alone would also be satisfied by a loop that patched nothing.
    assert (result != 0).any()


# --------------------------------------------------------------------------
# Data layer and perturbations
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def mechir_dataset(collection):
    import ir_datasets

    dataset = ir_datasets.load(DATASET)
    qrels = pd.DataFrame(dataset.qrels_iter())
    pairs = qrels[qrels["query_id"].isin(collection["query_ids"])].head(8)
    return MechIRDataset(DATASET, pairs=pairs)


def test_dataset_yields_real_query_document_pairs(mechir_dataset):
    assert len(mechir_dataset) > 0

    query, document = mechir_dataset[0]
    assert isinstance(query, str) and query.strip()
    assert isinstance(document, str) and document.strip()


def test_dot_collator_produces_model_ready_batches(mechir_dataset, bi_encoder):
    @perturbation
    def append_marker(document, query=None):
        return f"{document} MECHIR"

    collate = DotDataCollator(
        bi_encoder.tokenizer,
        transformation_func=append_marker,
        q_max_length=32,
        d_max_length=180,
    )
    batch = collate([mechir_dataset[i] for i in range(4)])

    assert set(batch) >= {"queries", "documents", "perturbed_documents"}
    for key in "queries", "documents", "perturbed_documents":
        assert batch[key]["input_ids"].shape[0] == 4

    scores, _, _, _ = bi_encoder.score(batch["queries"], batch["documents"])
    perturbed, _, _, _ = bi_encoder.score(
        batch["queries"], batch["perturbed_documents"]
    )
    assert torch.isfinite(scores).all()
    assert torch.isfinite(perturbed).all()


def test_cat_collator_emits_token_type_ids(mechir_dataset, cross_encoder):
    """token_type_ids must reach the model, or cross-encoder scores are wrong."""

    @perturbation
    def append_marker(document, query=None):
        return f"{document} MECHIR"

    collate = CatDataCollator(
        cross_encoder.tokenizer,
        transformation_func=append_marker,
        q_max_length=32,
        d_max_length=160,
    )
    batch = collate([mechir_dataset[i] for i in range(4)])

    expects_types = "token_type_ids" in cross_encoder.tokenizer.model_input_names
    assert ("token_type_ids" in batch["sequences"]) == expects_types

    scores, _ = cross_encoder.score(batch["sequences"])
    assert torch.isfinite(scores).all()


def test_injected_query_terms_raise_cross_encoder_scores(cross_encoder, collection):
    """A crude axiomatic check: repeating query terms in a random document
    should move a lexical cross-encoder's score upward."""
    negative = collection["negative"]
    stuffed = [(q, f"{d} {q} {q}") for q, d in negative]

    baseline = score_cross_encoder(cross_encoder, negative)
    boosted = score_cross_encoder(cross_encoder, stuffed)

    assert boosted.mean() > baseline.mean(), (
        f"term injection lowered the mean score: "
        f"{baseline.mean():.4f} -> {boosted.mean():.4f}"
    )


# --------------------------------------------------------------------------
# Qwen (opt-in: ~1.2GB checkpoints)
# --------------------------------------------------------------------------


@pytest.mark.skipif(
    os.environ.get("MECHIR_RUN_LARGE") != "1",
    reason="set MECHIR_RUN_LARGE=1 to download the Qwen checkpoints",
)
def test_qwen_reranker_separates_relevant_from_random(collection):
    from mechir import GenerativeRanker

    model = GenerativeRanker("Qwen/Qwen3-Reranker-0.6B")

    def score(pairs):
        texts = [f"<Query>: {q}\n<Document>: {d}\nRelevant:" for q, d in pairs]
        enc = model.tokenizer(
            texts,
            return_tensors="pt",
            padding="max_length",
            max_length=200,
            truncation=True,
        )
        scores, _ = model.score(
            {"input_ids": enc.input_ids, "attention_mask": enc.attention_mask}
        )
        return scores

    assert_separates(score(collection["positive"]), score(collection["negative"]))


# --------------------------------------------------------------------------
# LateInteraction / ColBERT
# --------------------------------------------------------------------------


@pytest.fixture(scope="module", params=COLBERTS)
def late_interaction(request):
    return LateInteraction(request.param)


def score_late_interaction(model, pairs, doc_length=180, q_length=32):
    """Score with ColBERT's own encoding conventions, not a plain batch.

    `encode_queries`/`encode_documents` apply the query and document
    markers, pad queries with `[MASK]` as query augmentation, and exclude
    document punctuation from the contraction. A plain tokenizer batch runs
    fine and scores lower, because it drops the expansion -- but it is not
    what the checkpoint was trained to receive.
    """
    scores, _, _, _ = model.score(
        model.encode_queries([q for q, _ in pairs], max_length=q_length),
        model.encode_documents([d for _, d in pairs], max_length=doc_length),
    )
    return scores


def test_late_interaction_separates_relevant_from_random(late_interaction, collection):
    assert_separates(
        score_late_interaction(late_interaction, collection["positive"]),
        score_late_interaction(late_interaction, collection["negative"]),
    )


def test_late_interaction_score_does_not_grow_with_padding(
    late_interaction, collection
):
    """The transposed-MaxSim regression, on real documents.

    The bug this class was written to fix reduced MaxSim the wrong way round,
    which made the score grow with the document length whatever the document
    said. Padding is the cleanest way to vary length while holding content
    fixed, and real Vaswani abstracts vary enough in length that the padded
    region differs per document rather than uniformly.

    Equality, not a correlation: masked MaxSim is exactly invariant here.
    """
    short = score_late_interaction(late_interaction, collection["positive"], 180)
    long = score_late_interaction(late_interaction, collection["positive"], 240)

    assert torch.allclose(short, long, atol=1e-4), (
        f"score moved with padding: {short.tolist()} -> {long.tolist()}"
    )


def test_late_interaction_patching_runs_on_real_data(late_interaction, collection):
    pairs = collection["positive"][:2]

    def encode(texts, length):
        enc = late_interaction.tokenizer(
            texts,
            return_tensors="pt",
            padding="max_length",
            max_length=length,
            truncation=True,
        )
        return {
            "input_ids": enc.input_ids,
            "attention_mask": enc.attention_mask,
        }

    queries = encode([q for q, _ in pairs], 16)
    documents = encode([d for _, d in pairs], 32)
    perturbed = encode([f"{q} {d}" for q, d in pairs], 32)

    out, _ = late_interaction.patch(
        queries, documents, perturbed, patch_type="head_all"
    )

    assert torch.isfinite(out).all()
    assert (out != 0).any(), "every head scored exactly zero, so nothing was patched"


# --------------------------------------------------------------------------
# SPLADE
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def splade():
    return Splade(SPLADE)


def score_splade(model, pairs, doc_length=180, q_length=32):
    queries = model.tokenizer(
        [q for q, _ in pairs],
        return_tensors="pt",
        padding="max_length",
        max_length=q_length,
        truncation=True,
    )
    docs = model.tokenizer(
        [d for _, d in pairs],
        return_tensors="pt",
        padding="max_length",
        max_length=doc_length,
        truncation=True,
    )
    scores, _, reps_d, _ = model.score(
        {"input_ids": queries.input_ids, "attention_mask": queries.attention_mask},
        {"input_ids": docs.input_ids, "attention_mask": docs.attention_mask},
    )
    return scores, reps_d


def test_splade_separates_relevant_from_random(splade, collection):
    positive, _ = score_splade(splade, collection["positive"])
    negative, _ = score_splade(splade, collection["negative"])
    assert_separates(positive, negative)


def test_splade_score_does_not_depend_on_padding(splade, collection):
    """Padding positions carry MLM logits, so an unmasked pool would drift."""
    short, _ = score_splade(splade, collection["positive"], 180)
    long, _ = score_splade(splade, collection["positive"], 240)

    assert torch.allclose(short, long, atol=1e-3), (
        f"score moved with padding: {short.tolist()} -> {long.tolist()}"
    )


def test_splade_representations_are_sparse_on_real_documents(splade, collection):
    """Sparsity is a property of the representation, so count exact zeros.

    Measured on Vaswani rather than asserted from the paper: these are 1970s
    engineering abstracts, out of domain for an MS MARCO-trained SPLADE, so
    the density is allowed to be looser than the ~0.3% the checkpoint reaches
    in domain. A bound of 5% still fails any implementation that has stopped
    being sparse at all.
    """
    _, reps_d = score_splade(splade, collection["positive"])
    density = (reps_d != 0).float().mean().item()

    assert 0 < density < 0.05, f"document density {density:.2%} is not sparse"


def test_splade_patching_runs_on_real_data(splade, collection):
    pairs = collection["positive"][:2]

    def encode(texts, length):
        enc = splade.tokenizer(
            texts,
            return_tensors="pt",
            padding="max_length",
            max_length=length,
            truncation=True,
        )
        return {"input_ids": enc.input_ids, "attention_mask": enc.attention_mask}

    out, _ = splade.patch(
        encode([q for q, _ in pairs], 16),
        encode([d for _, d in pairs], 32),
        encode([f"{q} {d}" for q, d in pairs], 32),
        patch_type="head_all",
    )

    assert torch.isfinite(out).all()
    assert (out != 0).any(), "every head scored exactly zero, so nothing was patched"


# --------------------------------------------------------------------------
# Permutation-valued metrics, on orderings a real ranker produced
# --------------------------------------------------------------------------


def rank_candidates(model, query, documents):
    """Rank ``documents`` for ``query`` with a cross-encoder, best first."""
    enc = model.tokenizer(
        [query] * len(documents),
        documents,
        return_tensors="pt",
        padding="max_length",
        max_length=200,
        truncation=True,
    )
    scores, _ = model.score(dict(enc))
    return scores.argsort(descending=True).tolist()


@pytest.fixture(scope="module")
def vaswani_candidates(collection):
    """One query and ten real candidate documents, two of them judged."""
    import ir_datasets

    dataset = ir_datasets.load(DATASET)
    docs = {d.doc_id: d.text for d in dataset.docs_iter()}
    query_id = collection["query_ids"][0]
    relevant = collection["relevant"][query_id]

    import ir_datasets as _ir

    queries = {q.query_id: q.text for q in _ir.load(DATASET).queries_iter()}
    rng = random.Random(SEED)
    pool = [d for d in sorted(docs) if d not in relevant]
    chosen = relevant[:2] + rng.sample(pool, 8)

    return queries[query_id], [docs[d] for d in chosen]


def test_metrics_measure_a_real_reordering(cross_encoder, vaswani_candidates):
    """The metrics must register a perturbation that moves a real ranking.

    Stuffing the query into one candidate is a crude but genuine axiomatic
    perturbation: it should pull that candidate up a lexical cross-encoder's
    ranking. The point of the assertion is the direction convention -- every
    metric reports *change*, so an ordering that moved must score above 0,
    and the identical ordering must score exactly 0.
    """
    query, documents = vaswani_candidates

    clean = rank_candidates(cross_encoder, query, documents)
    stuffed = list(documents)
    # Stuff the candidate the clean ranking put last, so there is room to move.
    stuffed[clean[-1]] = f"{documents[clean[-1]]} {query} {query}"
    patched = rank_candidates(cross_encoder, query, stuffed)

    assert clean != patched, "perturbation did not reorder, so nothing to measure"

    for name in ("kendall", "spearman", "top_k", "first_flip"):
        metric = (
            get_rank_metric(name) if name != "top_k" else get_rank_metric(name, k=3)
        )
        changed = metric(clean, patched)
        unchanged = metric(clean, clean)

        assert unchanged == 0.0, f"{name} reported {unchanged} for no change"
        assert 0.0 <= changed <= 1.0, f"{name} returned {changed}, out of [0, 1]"

    assert get_rank_metric("kendall")(clean, patched) > 0.0, (
        "the ranking demonstrably moved but kendall reported no change"
    )


def test_parser_reads_a_listwise_ordering_over_real_candidates(vaswani_candidates):
    """A listwise ranker emits text; it has to survive being read back.

    Uses the real candidate count, because the parser's handling of omitted
    and out-of-range indices depends on it.
    """
    _, documents = vaswani_candidates
    n = len(documents)

    # RankGPT-style prompts number candidates from 1, which is the parser's
    # default, and the ordering it returns is 0-indexed into the candidate
    # list like everything else in mechir. Both conventions are pinned here
    # because an off-by-one between them would not crash anything -- it would
    # quietly attribute every effect to the neighbouring document.
    order = parse_permutation(f"[4] > [2] > [{n}] > [1]", n=n)
    assert sorted(order) == list(range(n)), "parser dropped or invented candidates"
    assert order[:4] == [3, 1, n - 1, 0]

    zero_based = parse_permutation(
        f"[3] > [1] > [{n - 1}] > [0]", n=n, one_indexed=False
    )
    assert zero_based[:4] == [3, 1, n - 1, 0]

    # Out of range and duplicated, which real listwise output does constantly.
    recovered = parse_permutation(f"[1] > [1] > [{n + 50}] > [2]", n=n)
    assert sorted(recovered) == list(range(n))

    with pytest.raises(PermutationParseError):
        parse_permutation("I am unable to rank these documents.", n=n)


# --------------------------------------------------------------------------
# RankT5 (opt-in: ~1.7GB checkpoint)
# --------------------------------------------------------------------------


@pytest.mark.skipif(
    os.environ.get("MECHIR_RUN_LARGE") != "1",
    reason="set MECHIR_RUN_LARGE=1 to download the RankT5 checkpoint",
)
def test_rankt5_separates_relevant_from_random(collection):
    from mechir import RankT5

    model = RankT5(RANKT5)

    def score(pairs):
        texts = [f"Query: {q} Document: {d}" for q, d in pairs]
        enc = model.tokenizer(
            texts,
            return_tensors="pt",
            padding="max_length",
            max_length=200,
            truncation=True,
        )
        scores, _ = model.score(
            {"input_ids": enc.input_ids, "attention_mask": enc.attention_mask}
        )
        return scores

    assert_separates(score(collection["positive"]), score(collection["negative"]))


@pytest.mark.skipif(
    os.environ.get("MECHIR_RUN_LARGE") != "1",
    reason="set MECHIR_RUN_LARGE=1 to download the RankT5 checkpoint",
)
def test_rankt5_patching_uses_the_encoder_stack(collection):
    """RankT5 inherits MonoT5's encoder-stack hook naming, on real data.

    The same gap that broke MonoT5 patching would break RankT5 identically,
    because both are encoder-decoder models whose stacks are not named
    `blocks.{layer}`. RankT5 overrides no hook naming at all, so this asserts
    the inherited strategy really resolves.
    """
    from mechir import RankT5

    model = RankT5(RANKT5)
    query, document = collection["positive"][0]

    def encode(text):
        enc = model.tokenizer(
            [text],
            return_tensors="pt",
            padding="max_length",
            max_length=128,
            truncation=True,
        )
        return {"input_ids": enc.input_ids, "attention_mask": enc.attention_mask}

    clean = encode(f"Query: {query} Document: {document}")
    perturbed = encode(f"Query: {query} Document: {query} {document}")
    assert not torch.allclose(model.score(clean)[0], model.score(perturbed)[0]), (
        "perturbation did not move the score, so there is nothing to patch"
    )

    result = model.patch(clean, perturbed, patch_type="head_all")

    assert result.shape == (model._model.cfg.n_layers, model._model.cfg.n_heads)
    assert torch.isfinite(result).all()
    assert (result != 0).any()


# --------------------------------------------------------------------------
# Hooked generation turn, over real retrieved context
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def reader():
    from transformer_lens.model_bridge import TransformerBridge

    return TransformerBridge.boot_transformers(READER, device="cpu")


@pytest.fixture(scope="module")
def vaswani_context(reader, vaswani_candidates):
    """A reader prompt built from real Vaswani abstracts."""
    from mechir.rag import ContextBuilder

    query, documents = vaswani_candidates
    builder = ContextBuilder(reader.tokenizer, max_document_tokens=48)
    # Four documents keeps the prompt inside a small reader's context window
    # while still giving the attribution metrics more than one span to choose
    # between.
    return builder.build(query, documents[:4], list(range(4)), answer=None)


def test_rollout_generates_a_turn_over_retrieved_documents(reader, vaswani_context):
    from mechir.rag import generate_turn

    turn = generate_turn(reader, vaswani_context, max_new_tokens=8)

    assert turn.span.start == vaswani_context.length
    assert len(turn) <= 8
    assert torch.equal(turn.generated_ids, turn.token_ids)
    # The prompt must survive as a strict prefix, or the document spans the
    # context carries no longer index the sequence they describe.
    assert torch.equal(
        turn.input_ids[0, : vaswani_context.length],
        vaswani_context.input_ids[0],
    )
    assert turn.cache is not None
    assert turn.cache["blocks.0.hook_resid_post"].shape[1] == vaswani_context.length


def test_rollout_is_deterministic_and_patchable_on_real_context(
    reader, vaswani_context
):
    """Two greedy rollouts must agree, and a patch must be able to move one.

    This is the property the whole primitive exists for: without it, a
    difference between a clean and a patched rollout cannot be attributed to
    the patch. Zeroing the whole residual stream at layer 0 is a
    deliberately brutal intervention -- a subtle one is not guaranteed to
    change a greedy argmax over only a few tokens, which would make the
    assertion flaky for reasons that say nothing about correctness.
    """
    from mechir.rag import generate_turn

    baseline = generate_turn(reader, vaswani_context, max_new_tokens=6)
    repeat = generate_turn(reader, vaswani_context, max_new_tokens=6)

    assert baseline.divergence(repeat) is None, "greedy decoding was not reproducible"

    def zero_resid(activation, hook):
        return torch.zeros_like(activation)

    patched = generate_turn(
        reader,
        vaswani_context,
        max_new_tokens=6,
        fwd_hooks=[("blocks.0.hook_resid_post", zero_resid)],
    )

    assert patched.divergence(baseline) is not None, (
        "zeroing the layer-0 residual stream did not change the generated turn"
    )


def test_generated_turn_scores_through_the_existing_reader_metrics(
    reader, vaswani_context
):
    """`as_context()` must make a generated turn readable by the metrics."""
    from mechir.rag import answer_logprob, attention_to_documents, generate_turn

    turn = generate_turn(reader, vaswani_context, max_new_tokens=6)
    scored = turn.as_context()

    assert scored.answer_start == turn.span.start

    logprob = answer_logprob(reader, scored)
    assert torch.isfinite(torch.as_tensor(logprob)).all()

    attention = attention_to_documents(reader, scored)
    assert set(attention) == {0, 1, 2, 3}
    assert all(value >= 0 for value in attention.values())

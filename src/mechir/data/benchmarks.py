"""Benchmark loaders that yield candidate sets with labels.

``Pipeline`` needs a query, a fixed set of candidate documents, and -- for
reader-side metrics -- a gold answer. These loaders produce exactly that,
plus per-document relevance labels so a causal measure can be scored
against ground truth rather than only inspected.

Three benchmarks. TREC DL covers the ranker side; HotpotQA and MuSiQue
cover the reader side, and the pair of them is deliberate -- HotpotQA
permits single-hop shortcuts that MuSiQue is built to exclude, so running
both separates a finding about the reader from one about the dataset.

TREC Deep Learning 2019/2020 has graded judgements (0-3) over MS MARCO
passages and no answers, so it serves ranker-side work. Note the corpus is
8.8M passages and ir_datasets will download it on first use.

HotpotQA comes from the HuggingFace ``hotpot_qa`` distractor config rather
than ir_datasets. ``beir/hotpotqa`` exposes only ``(query_id, text)``, with
no answer field, so reader metrics cannot be computed from it. The
distractor config instead gives ten paragraphs per question -- two
supporting and eight distractors -- with the answer string, which is a
ready-made labelled candidate set needing no retrieval and no 5.2M-document
corpus.

For the record, the BEIR splits do join back to HotpotQA by query id if you
need the retrieval view: ``beir/hotpotqa/dev`` matches HotpotQA *train*
(5447/5447) and ``beir/hotpotqa/test`` matches *validation* (7405/7405).
BEIR re-split the data, which is why dev does not map to validation.
"""

import logging
import random
from dataclasses import dataclass, field
from typing import Dict, Iterator, List, Optional, Sequence

logger = logging.getLogger(__name__)


@dataclass
class RagExample:
    """One query with a fixed, labelled candidate set."""

    query_id: str
    query: str
    documents: List[str]
    relevance: List[int]
    doc_ids: List[str] = field(default_factory=list)
    answer: Optional[str] = None

    def __post_init__(self) -> None:
        if len(self.documents) != len(self.relevance):
            raise ValueError(
                f"{len(self.documents)} documents but "
                f"{len(self.relevance)} relevance labels"
            )

    @property
    def relevant(self) -> List[int]:
        """Indices of documents judged relevant (label > 0)."""
        return [i for i, label in enumerate(self.relevance) if label > 0]

    @property
    def irrelevant(self) -> List[int]:
        return [i for i, label in enumerate(self.relevance) if label <= 0]


def load_trec_dl(
    year: int = 2019,
    max_queries: Optional[int] = None,
    max_documents: int = 10,
    min_relevant: int = 1,
    seed: int = 0,
) -> List[RagExample]:
    """Judged candidate sets from TREC Deep Learning 2019 or 2020.

    Each example holds the highest-graded judged passages for one query plus
    judged non-relevant ones, capped at ``max_documents``. Keeping the pool
    small and fixed is deliberate: the interventions in ``mechir.rag``
    reorder and ablate a *fixed* candidate set, so a full ranked list is
    neither needed nor wanted.

    There are no answers in TREC DL, so ``answer`` is ``None`` and
    reader-side metrics do not apply.
    """
    import ir_datasets

    if year not in (2019, 2020):
        raise ValueError(f"TREC DL year must be 2019 or 2020, got {year}")

    dataset = ir_datasets.load(f"msmarco-passage/trec-dl-{year}/judged")
    queries = {q.query_id: q.text for q in dataset.queries_iter()}

    by_query: Dict[str, List[tuple]] = {}
    for qrel in dataset.qrels_iter():
        by_query.setdefault(qrel.query_id, []).append((qrel.doc_id, qrel.relevance))

    store = dataset.docs_store()
    rng = random.Random(seed)
    examples: List[RagExample] = []

    for query_id in sorted(by_query):
        judged = by_query[query_id]
        positives = sorted((j for j in judged if j[1] > 0), key=lambda j: -j[1])
        negatives = [j for j in judged if j[1] <= 0]
        if len(positives) < min_relevant:
            continue

        rng.shuffle(negatives)
        half = max(1, max_documents // 2)
        chosen = positives[:half] + negatives[: max_documents - len(positives[:half])]
        if not chosen:
            continue
        rng.shuffle(chosen)

        doc_ids = [doc_id for doc_id, _ in chosen]
        texts = [store.get(doc_id).text for doc_id in doc_ids]
        examples.append(
            RagExample(
                query_id=query_id,
                query=queries[query_id],
                documents=texts,
                relevance=[label for _, label in chosen],
                doc_ids=doc_ids,
            )
        )
        if max_queries is not None and len(examples) >= max_queries:
            break

    return examples


def load_hotpotqa(
    split: str = "validation",
    max_queries: Optional[int] = None,
    only_supported: bool = True,
) -> List[RagExample]:
    """Labelled candidate sets from the HotpotQA distractor config.

    Each example is one question with its ten candidate paragraphs, labelled
    1 for a supporting paragraph and 0 for a distractor, plus the gold
    answer. That makes it the natural benchmark for the causal ablation
    measures: ``document_necessity`` can be scored directly against which
    paragraphs actually support the answer.
    """
    from datasets import load_dataset

    data = load_dataset("hotpot_qa", "distractor", split=split, trust_remote_code=True)

    examples: List[RagExample] = []
    skipped = 0

    for row in data:
        titles = row["context"]["title"]
        sentences = row["context"]["sentences"]
        supporting = set(row["supporting_facts"]["title"])

        relevance = [1 if title in supporting else 0 for title in titles]
        if only_supported and sum(relevance) == 0:
            skipped += 1
            continue

        examples.append(
            RagExample(
                query_id=row["id"],
                query=row["question"],
                documents=[
                    f"{t}. {''.join(s)}"
                    for t, s in zip(titles, sentences, strict=False)
                ],
                relevance=relevance,
                doc_ids=list(titles),
                answer=row["answer"],
            )
        )
        if max_queries is not None and len(examples) >= max_queries:
            break

    if skipped:
        logger.warning(
            "skipped %d HotpotQA questions whose supporting titles were "
            "absent from their candidate paragraphs",
            skipped,
        )
    return examples


def load_musique(
    split: str = "validation",
    max_queries: Optional[int] = None,
    hops: Optional[int] = None,
    max_documents: Optional[int] = 10,
    seed: int = 0,
) -> List[RagExample]:
    """Labelled candidate sets from MuSiQue-Answerable.

    The same shape as :func:`load_hotpotqa`, and the reason to prefer it:
    HotpotQA permits single-hop shortcuts, which is not a detail here
    because the causal measures in :mod:`mechir.rag.multihop` are trying to
    detect exactly that. MuSiQue composes its questions from single-hop
    pairs chosen so that no step is answerable without the previous one, and
    reports a far lower disconnected-reasoning score than HotpotQA as a
    result. An interaction effect that survives on MuSiQue is about the
    reader; one that only appears on HotpotQA is about the dataset.

    It does *not* fix contamination. The paragraphs are Wikipedia, so the
    underlying facts sit in most pretraining corpora either way -- that is a
    separate problem needing counterfactual contexts or popularity
    stratification, not a different multi-hop set.
    """
    from datasets import load_dataset

    data = load_dataset("dgslibisey/MuSiQue", split=split)
    rng = random.Random(seed)

    examples: List[RagExample] = []
    skipped = 0

    for row in data:
        paragraphs = row["paragraphs"]
        supporting = [p for p in paragraphs if p["is_supporting"]]
        distractors = [p for p in paragraphs if not p["is_supporting"]]

        if not supporting:
            skipped += 1
            continue
        if hops is not None and len(supporting) != hops:
            continue

        kept = list(paragraphs)
        if max_documents is not None and len(kept) > max_documents:
            room = max_documents - len(supporting)
            if room < 0:
                skipped += 1
                continue
            kept = supporting + rng.sample(distractors, room)
            # Sample, then restore the original order: position is a strong
            # cue for a reader, and leaving the gold paragraphs bunched at
            # the front would hand the causal measures a confound.
            kept.sort(key=lambda p: p["idx"])

        examples.append(
            RagExample(
                query_id=row["id"],
                query=row["question"],
                documents=[f"{p['title']}. {p['paragraph_text']}" for p in kept],
                relevance=[int(p["is_supporting"]) for p in kept],
                doc_ids=[str(p["idx"]) for p in kept],
                answer=row["answer"],
            )
        )
        if max_queries is not None and len(examples) >= max_queries:
            break

    if skipped:
        logger.warning(
            "skipped %d MuSiQue questions with no supporting paragraph or "
            "more supporting paragraphs than max_documents",
            skipped,
        )
    return examples


def sample_filler(
    examples: Sequence[RagExample],
    exclude: int,
    count: int,
    seed: int = 0,
) -> List[str]:
    """Neutral replacement documents drawn from *other* queries.

    Resample ablation needs replacements that carry no evidence for the
    query under test. Documents from a different query satisfy that while
    staying in-distribution, which rotating the candidate set does not --
    see ``mechir.rag.ablation``.
    """
    pool = [
        document
        for index, example in enumerate(examples)
        if index != exclude
        for document in example.documents
    ]
    if not pool:
        raise ValueError("need at least two examples to sample filler from")

    rng = random.Random(seed)
    return [rng.choice(pool) for _ in range(count)]


def iter_examples(examples: Sequence[RagExample]) -> Iterator[RagExample]:
    """Yield examples that carry an answer, for reader-side work."""
    for example in examples:
        if example.answer:
            yield example


__all__ = [
    "RagExample",
    "load_trec_dl",
    "load_hotpotqa",
    "load_musique",
    "sample_filler",
    "iter_examples",
]

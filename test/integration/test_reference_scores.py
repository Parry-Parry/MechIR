"""Released checkpoints must reproduce the library they were published for."""

import os

import pytest
import torch
from transformers import (
    AutoModel,
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

from mechir import Cat, Dot, LateInteraction

QUERIES = ["what is a cat", "how do transistors amplify a signal?"]
DOCUMENTS = [
    "A cat is a small, domesticated animal.",
    "A transistor amplifies current: a small base current controls a larger "
    "one (gain).",
]
#: MaxSim of every query with every document, from PyLate on CPU in float32.
PYLATE_SCORES = [[6.676487, 6.383166], [9.011215, 9.406390]]

needs_large = pytest.mark.skipif(
    os.environ.get("MECHIR_RUN_LARGE") != "1",
    reason="set MECHIR_RUN_LARGE=1 to download the Qwen checkpoints",
)


@pytest.mark.parametrize(
    ("name", "pooling"),
    [
        ("Alibaba-NLP/gte-modernbert-base", "cls"),
        pytest.param("Qwen/Qwen3-Embedding-0.6B", "last", marks=needs_large),
    ],
)
def test_embedder_matches_huggingface(name, pooling):
    model = Dot(name, pooling_type=pooling)
    enc = model.tokenizer(QUERIES + DOCUMENTS, return_tensors="pt", padding=True)
    # Tokenised separately, so an altered tokenizer cannot cancel out.
    own = AutoTokenizer.from_pretrained(name)(
        QUERIES + DOCUMENTS, return_tensors="pt", padding=True
    )
    reference = AutoModel.from_pretrained(name, dtype=torch.float32).eval()

    with torch.no_grad():
        hidden = reference(**own).last_hidden_state
        got = model.forward(enc.input_ids, enc.attention_mask).cpu()

    expected = model._pooling(hidden, own.attention_mask)
    assert torch.allclose(got, expected, atol=2e-3)


def test_reranker_matches_huggingface():
    name = "Alibaba-NLP/gte-reranker-modernbert-base"
    model = Cat(name)
    enc = model.tokenizer(QUERIES, DOCUMENTS, return_tensors="pt", padding=True)
    own = AutoTokenizer.from_pretrained(name)(
        QUERIES, DOCUMENTS, return_tensors="pt", padding=True
    )
    reference = AutoModelForSequenceClassification.from_pretrained(
        name, dtype=torch.float32
    ).eval()

    with torch.no_grad():
        expected = reference(**own).logits[:, 0]
    scores, _ = model.score(dict(enc))

    assert torch.allclose(scores.cpu(), expected, atol=1e-3)


def test_late_interaction_matches_pylate():
    model = LateInteraction("lightonai/GTE-ModernColBERT-v1")
    scores = [
        [
            model.score(model.encode_queries([q]), model.encode_documents([d]))[0]
            for d in DOCUMENTS
        ]
        for q in QUERIES
    ]

    assert torch.allclose(torch.tensor(scores), torch.tensor(PYLATE_SCORES), atol=1e-3)

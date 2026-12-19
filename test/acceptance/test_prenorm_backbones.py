"""Pre-norm backbones must reproduce HuggingFace's ``last_hidden_state``.

Regression: the hidden state was read off the last residual stream, which is
right for BERT but skips the final norm of ModernBERT and every decoder, so
Qwen3-Embedding returned vectors that looked plausible and were wrong. Uses
tiny random models, so it needs no checkpoint and runs on every push.
"""

import pytest
import torch
from transformers import (
    AutoModel,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    ModernBertConfig,
    ModernBertForSequenceClassification,
    ModernBertModel,
    Qwen3Config,
    Qwen3ForCausalLM,
)

from mechir import Cat, Dot

# Only the tokenizer is downloaded. TransformerLens strips its special tokens.
TOKENIZER = "Alibaba-NLP/gte-modernbert-base"
SIZES = {
    "vocab_size": 50368,
    "hidden_size": 32,
    "intermediate_size": 48,
    "num_hidden_layers": 4,
    "num_attention_heads": 4,
    "pad_token_id": 50283,
}
TEXTS = ["what is a cat", "a cat is a small domesticated animal " * 4]


def modernbert_config(**kwargs) -> ModernBertConfig:
    """Alternating global and narrow sliding-window layers, as released models."""
    return ModernBertConfig(
        **SIZES,
        local_attention=8,
        global_attn_every_n_layers=2,
        bos_token_id=50281,
        cls_token_id=50281,
        eos_token_id=50282,
        sep_token_id=50282,
        **kwargs,
    )


def build(name: str):
    torch.manual_seed(0)
    if name == "modernbert":
        return ModernBertModel(modernbert_config())
    if name == "qwen3":
        return Qwen3ForCausalLM(Qwen3Config(**SIZES, num_key_value_heads=2, head_dim=8))
    pooling = name.removeprefix("reranker-")
    return ModernBertForSequenceClassification(
        modernbert_config(num_labels=1, classifier_pooling=pooling)
    )


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    """Saves a tiny random model with a real tokenizer and returns its path."""

    def save(name: str) -> str:
        path = tmp_path_factory.mktemp(name)
        build(name).save_pretrained(path)
        AutoTokenizer.from_pretrained(TOKENIZER).save_pretrained(path)
        return str(path)

    return save


def encode(tokenizer, *texts):
    enc = tokenizer(*texts, return_tensors="pt", padding=True)
    return {"input_ids": enc.input_ids, "attention_mask": enc.attention_mask}


@pytest.mark.parametrize(
    ("name", "pooling"),
    [("modernbert", "cls"), ("modernbert", "mean"), ("qwen3", "last")],
)
def test_embeddings_match_huggingface(checkpoint, name, pooling):
    path = checkpoint(name)
    model = Dot(path, pooling_type=pooling)
    batch = encode(model.tokenizer, TEXTS)
    reference = AutoModel.from_pretrained(path, dtype=torch.float32).eval()

    with torch.no_grad():
        hidden = reference(**batch).last_hidden_state
        got = model.forward(**batch)
        cached, _ = model.run_with_cache(batch["input_ids"], batch["attention_mask"])

    expected = model._pooling(hidden, batch["attention_mask"])
    assert torch.allclose(got.cpu(), expected, atol=1e-4)
    assert torch.allclose(cached.cpu(), expected, atol=1e-4)


def test_special_tokens_survive(checkpoint):
    """Regression: the bridge's tokenizer drops the tokens these models pool."""
    path = checkpoint("modernbert")
    expected = AutoTokenizer.from_pretrained(path)(TEXTS).input_ids

    assert Dot(path).tokenizer(TEXTS).input_ids == expected
    assert expected[0][0] == 50281 and expected[0][-1] == 50282


@pytest.mark.parametrize("pooling", ["cls", "mean"])
def test_modernbert_reranker_matches_huggingface(checkpoint, pooling):
    path = checkpoint(f"reranker-{pooling}")
    model = Cat(path)
    batch = encode(model.tokenizer, ["what is a cat"] * 2, TEXTS)
    reference = AutoModelForSequenceClassification.from_pretrained(
        path, dtype=torch.float32
    ).eval()

    with torch.no_grad():
        expected = reference(**batch).logits[:, 0]
    scores, _ = model.score(batch)
    cached, _ = model.score(batch, cache=True)

    assert torch.allclose(scores.cpu(), expected, atol=1e-4)
    assert torch.allclose(cached.cpu(), expected, atol=1e-4)


@pytest.mark.parametrize(
    ("name", "pooling"), [("modernbert", "mean"), ("qwen3", "last")]
)
def test_pattern_patch_equals_editing_the_pattern(checkpoint, name, pooling):
    """Both backbones honour ``hook_pattern``, so the two routes must agree.

    Qwen3 here has fewer value heads than query heads, which is the case the
    value-head lookup exists for.
    """
    model = Dot(checkpoint(name), pooling_type=pooling)
    clean = encode(model.tokenizer, ["a cat is a small animal cat"])
    corrupt = encode(model.tokenizer, ["a cat is a small animal a"])
    _, cache = model.run_with_cache(clean["input_ids"], clean["attention_mask"])
    layer, head, pos = 1, 3, corrupt["input_ids"].shape[1] - 1
    pattern_hook = f"blocks.{layer}.attn.hook_pattern"

    def edit(pattern, hook):
        pattern = pattern.clone()
        pattern[:, head, pos] = cache[pattern_hook][:, head, pos]
        return pattern

    with torch.no_grad():
        direct = model.run_with_hooks(**corrupt, fwd_hooks=[(pattern_hook, edit)])
        ours = model.run_with_hooks(
            **corrupt, fwd_hooks=model._pattern_patch_hooks(layer, head, pos, cache)
        )
        unpatched = model.forward(**corrupt)

    assert not torch.allclose(direct, unpatched, atol=1e-6)
    assert torch.allclose(ours, direct, atol=1e-5)

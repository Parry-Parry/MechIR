"""Score a real cross-encoder on an accelerator from CPU inputs.

The unit twin of this pins the helper; this pins the thing that actually
broke. Skipped where there is no accelerator, because on a CPU-only
machine it cannot fail -- which is exactly how the defect reached a green
suite in the first place.
"""

import pytest
import torch

from mechir import Cat

MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

accelerator = pytest.mark.skipif(
    not (torch.backends.mps.is_available() or torch.cuda.is_available()),
    reason="no accelerator, so CPU inputs cannot be on the wrong device",
)


@pytest.fixture(scope="module")
def device() -> str:
    return "mps" if torch.backends.mps.is_available() else "cuda"


@accelerator
def test_cat_scores_cpu_inputs_on_an_accelerator(device):
    """Regression: RuntimeError: Passed CPU tensor to MPS op.

    Every RAG experiment tokenises and passes the batch straight in,
    leaving it on the CPU while the model sits on the accelerator.
    """
    model = Cat(MODEL, device=device)
    encoded = model.tokenizer(
        ["what is a cat"] * 2,
        ["a cat is a small domesticated animal", "the stock market fell"],
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=32,
    )
    assert encoded.input_ids.device.type == "cpu"

    scores, _ = model.score(dict(encoded))

    assert torch.isfinite(scores).all()
    # Ordering, not values: this is about devices, and the numbers are
    # pinned against HuggingFace in test_cat_cross_encoder.py.
    assert scores[0] > scores[1]


@accelerator
def test_patching_runs_from_cpu_inputs(device):
    """The patching path reaches the model through `run_with_cache`."""
    model = Cat(MODEL, device=device)

    def batch(documents):
        encoded = model.tokenizer(
            ["what is a cat"] * 2,
            documents,
            return_tensors="pt",
            padding="max_length",
            max_length=16,
            truncation=True,
        )
        return dict(encoded)

    out, _ = model.patch(
        batch(["a cat is a small animal", "the stock market fell"]),
        batch(["a cat is a small animal cat", "the stock market cat"]),
        patch_type="head_all",
    )

    assert torch.isfinite(out).all()

"""Record ``head_by_pos`` patching, to compare TransformerLens versions.

Run once on the TransformerLens 2 line (branch ``legacy/tl2``) to write the
reference in ``test/fixtures/tl2_baseline/head_by_pos.npz``:

    MECHIR_DEVICE=cpu python scripts/tl4/dump_head_by_pos.py out.npz
"""

import sys

import numpy as np

from mechir import Cat, MonoT5

CAT = "cross-encoder/ms-marco-MiniLM-L-6-v2"
MONOT5 = "castorini/monot5-small-msmarco-10k"
QUERY = "what is a cat"
DOCUMENT = "a cat is a small domesticated animal a"
PERTURBED = "a cat is a small domesticated animal cat"
T5_TEMPLATE = "Query: {} Document: {} Relevant:"
LENGTH = 30
CAT_HEADS = [(0, 1), (3, 2), (5, 7)]
T5_HEADS = [(0, 1), (3, 2)]


def encode(tokenizer, *texts):
    """One padded item, keeping whichever keys the tokenizer emits."""
    return dict(
        tokenizer(
            *[[text] for text in texts],
            return_tensors="pt",
            padding="max_length",
            max_length=LENGTH,
            truncation=True,
        )
    )


def head_by_pos(model, document, perturbed, heads) -> np.ndarray:
    """``(2, len(heads), LENGTH)``: the ``z`` plane, then ``pattern``."""
    result, _ = model.patch(
        document, perturbed, patch_type="head_by_pos", layer_head_list=heads
    )
    return result.cpu().numpy()


def cat_map() -> np.ndarray:
    """The cross-encoder map."""
    model = Cat(CAT)
    return head_by_pos(
        model,
        encode(model.tokenizer, QUERY, DOCUMENT),
        encode(model.tokenizer, QUERY, PERTURBED),
        CAT_HEADS,
    )


def monot5_map() -> np.ndarray:
    """The MonoT5 map."""
    model = MonoT5(MONOT5)
    return head_by_pos(
        model,
        encode(model.tokenizer, T5_TEMPLATE.format(QUERY, DOCUMENT)),
        encode(model.tokenizer, T5_TEMPLATE.format(QUERY, PERTURBED)),
        T5_HEADS,
    )


if __name__ == "__main__":
    np.savez(sys.argv[1], cat=cat_map(), monot5=monot5_map())

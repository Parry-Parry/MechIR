"""Inputs must reach the model's device without the caller saying so.

Callers tokenise and hand the batch straight to `score`, which is what
every experiment script does and what `test_cat_cross_encoder.py` does.
That works whenever the model happens to be on the CPU and fails with
`RuntimeError: Passed CPU tensor to MPS op` the moment it is not -- which
is why it survived a full green suite: every run of it set
`MECHIR_DEVICE=cpu`.
"""

import torch

from mechir.modelling.bridge import BridgeHookMixin, to_device


def test_none_passes_through():
    """`attention_mask` and `token_type_ids` are routinely absent."""
    assert to_device("cpu", None) == (None,)


def test_every_tensor_is_moved():
    moved = to_device("cpu", torch.ones(2), None, torch.zeros(3))

    assert [None if t is None else str(t.device) for t in moved] == [
        "cpu",
        None,
        "cpu",
    ]


def test_target_device_prefers_the_families_own_attribute():
    class Family(BridgeHookMixin):
        _device = "meta"

    assert Family()._target_device() == "meta"


def test_target_device_falls_back_to_the_wrapped_model():
    """A family that forgets to set `_device` still coerces its inputs.

    Better than raising from inside an embedding lookup several frames
    down, which is how the original defect presented.
    """

    class Family(BridgeHookMixin):
        def __init__(self):
            self._model = torch.nn.Linear(2, 2)

    assert Family()._target_device() == torch.device("cpu")

import torch

# Devices mechir can legitimately resolve to. "mps" matters for local
# development on Apple silicon.
VALID_DEVICE_TYPES = {"cpu", "cuda", "mps"}


def test_resolve_device_returns_a_string():
    """``resolve_device`` returns a device *string*.

    It used to wrap TransformerLens's ``get_device``, which returned a
    ``torch.device`` because ``HookedTransformerConfig`` assigned it
    straight onto ``cfg.device``. That config class is gone with
    TransformerLens 4, and the value now goes to
    ``TransformerBridge.boot_transformers(device=...)`` and ``Tensor.to``,
    both of which take a string.
    """
    from mechir.util import resolve_device

    device = resolve_device()
    assert isinstance(device, str)
    # Must be something torch accepts, not just any string.
    torch.device(device)


def test_resolve_device_honours_an_explicit_preference():
    from mechir.util import resolve_device

    assert resolve_device("cpu") == "cpu"

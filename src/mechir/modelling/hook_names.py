"""Hook naming: how a ``(component, layer)`` pair becomes a hook name.

:func:`get_act_name` names the hooks of a transformer stack
``blocks.{layer}.…``. That is right for the encoder-only and decoder-only
backbones behind :class:`~mechir.Dot`, :class:`~mechir.Cat` and
:class:`~mechir.GenerativeRanker`, and wrong for encoder-decoders, which
register two stacks, named ``encoder_blocks`` and ``decoder_blocks`` by
TransformerLens 4 (plain ``encoder``/``decoder`` under 2.x) -- so
:class:`~mechir.MonoT5`'s hooks are ``encoder_blocks.{layer}.…`` and a
``blocks.…`` lookup raises ``KeyError``.

Naming is therefore a property of the architecture, not something the patching
loops can hardcode. Each ranker exposes one of these strategies through
``PatchedMixin._hook_names`` and the loops ask it for every hook they install.
"""

from typing import Protocol

from mechir.modelling._tl_compat import get_act_name

# Under TransformerLens 2 each ranker was a HookedRootModule wrapping its
# backbone on ``self._model``, so setup() registered the backbone's hooks
# under that attribute and every name carried a ``_model.`` prefix. The
# bridge owns its own registry and names hooks from its own root, so the
# prefix is now empty. Kept as a constant because encoder-decoders still
# rewrite the stack name and the two concerns are separate.
MODEL_PREFIX = ""

# The stack name TransformerLens itself emits, and so the one to rewrite.
BLOCKS = "blocks"


class HookNameStrategy(Protocol):
    """Maps a TransformerLens component and layer index to a hook name."""

    def __call__(self, component: str, layer: int) -> str:
        """Return the fully qualified hook name."""
        ...


class StackHookNames:
    """Hook names for one transformer stack of a hooked backbone."""

    def __init__(self, stack: str = BLOCKS, prefix: str = MODEL_PREFIX) -> None:
        self.stack = stack
        self.prefix = prefix

    def __call__(self, component: str, layer: int) -> str:
        """Return the fully qualified hook name for ``component`` at ``layer``."""
        name = get_act_name(component, layer)
        if self.stack != BLOCKS:
            name = name.replace(BLOCKS, self.stack, 1)
        return self.prefix + name


#: Single-stack backbones: encoder-only and decoder-only rankers.
BLOCK_HOOK_NAMES = StackHookNames(BLOCKS)

#: The encoder stack of an encoder-decoder backbone. Patching runs here
#: because the positions being patched are the encoder's input tokens.
ENCODER_HOOK_NAMES = StackHookNames("encoder_blocks")

#: The decoder stack of an encoder-decoder backbone.
DECODER_HOOK_NAMES = StackHookNames("decoder_blocks")


__all__ = [
    "BLOCKS",
    "BLOCK_HOOK_NAMES",
    "DECODER_HOOK_NAMES",
    "ENCODER_HOOK_NAMES",
    "HookNameStrategy",
    "MODEL_PREFIX",
    "StackHookNames",
]

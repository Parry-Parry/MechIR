"""Hooked ranker families and the machinery they share.

The ranker classes and the vendored encoder architectures are resolved on
first access rather than at import. They pull TransformerLens internals
that 4.x removed, and importing them eagerly meant that modules with no
such dependency -- `hook_names`, and everything in `mechir.rag` that
reaches it -- could not be imported at all on 4.x. See docs/upgrading.md.
"""

from .hook_names import BLOCK_HOOK_NAMES as BLOCK_HOOK_NAMES
from .hook_names import DECODER_HOOK_NAMES as DECODER_HOOK_NAMES
from .hook_names import ENCODER_HOOK_NAMES as ENCODER_HOOK_NAMES
from .hook_names import HookNameStrategy as HookNameStrategy
from .hook_names import StackHookNames as StackHookNames

_LAZY = {
    "Cat": ".cat",
    "Dot": ".dot",
    "GenerativeRanker": ".generative",
    "LateInteraction": ".late_interaction",
    "MonoT5": ".t5",
    "RankT5": ".rankt5",
    "Splade": ".splade",
    "PatchedMixin": ".patched",
    "POOLING": ".backbones",
    "architectures": ".architectures",
    "hooked": ".hooked",
}


def __getattr__(name):
    if name in _LAZY:
        from importlib import import_module

        module = import_module(_LAZY[name], __name__)
        value = module if name in ("architectures", "hooked") else getattr(module, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(_LAZY))


__all__ = [
    "architectures",
    "hooked",
    "BLOCK_HOOK_NAMES",
    "DECODER_HOOK_NAMES",
    "ENCODER_HOOK_NAMES",
    "HookNameStrategy",
    "StackHookNames",
    "PatchedMixin",
    "Cat",
    "Dot",
    "LateInteraction",
    "Splade",
    "MonoT5",
    "RankT5",
    "GenerativeRanker",
    "POOLING",
]

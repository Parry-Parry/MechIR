"""Shared TransformerLens 4 backbone for the ranker families.

`TransformerBridge` carries the hook surface but is not a
`HookedRootModule`, so the rankers wrap one and delegate rather than
nesting it. The delegated names are what `PatchedMixin` calls.

It also loads sequence-classification checkpoints as masked LMs and drops
the task head -- 101 of the 105 tensors in a MiniLM cross-encoder come
back bit-identical and the four that do not are the pooler and classifier.
Each ranker therefore owns its own head, which is where it belonged.
"""

from typing import Optional

import torch
import torch.nn as nn
from transformer_lens.model_bridge import TransformerBridge
from transformers import AutoConfig, AutoModel, AutoTokenizer

from mechir.modelling.modernbert import is_modernbert, register_modernbert

#: Architectures whose last block's output already is ``last_hidden_state``.
#: They normalise after each sublayer, so there is no final norm in the body;
#: the bridge's ``ln_final`` is part of their masked-LM head instead.
POST_NORM_ENCODERS = ("BertForMaskedLM", "RobertaForMaskedLM")


def resolve_device(device: Optional[str] = None) -> str:
    from mechir.util import resolve_device as _resolve

    return _resolve(device)


def hf_architecture(model_name_or_path: str) -> str:
    """The checkpoint's declared architecture, or "" when it declares none."""
    config = AutoConfig.from_pretrained(model_name_or_path)
    architectures = getattr(config, "architectures", None) or []
    return architectures[0] if architectures else ""


def boot_bridge(model_name_or_path: str, device, **kwargs) -> TransformerBridge:
    """Boot a checkpoint's hooked body, whatever task head it carries."""
    if not is_modernbert(hf_architecture(model_name_or_path)):
        return TransformerBridge.boot_transformers(
            model_name_or_path, device=device, **kwargs
        )
    register_modernbert()
    # The adapter maps the bare encoder, and the bridge picks its own model
    # class from the architecture name, so the body is loaded here. dtype is
    # explicit because some of these checkpoints are published in float16.
    body = AutoModel.from_pretrained(
        model_name_or_path,
        dtype=kwargs.get("dtype") or torch.float32,
        attn_implementation="eager",
    ).eval()
    return TransformerBridge.boot_transformers(
        model_name_or_path, hf_model=body, device=device, **kwargs
    )


def load_tokenizer(model_name_or_path: str):
    """The checkpoint's own tokenizer, able to pad.

    Not the bridge's: TransformerLens reconfigures the one it attaches, which
    strips ``[CLS]`` and ``[SEP]`` from ModernBERT input and the final
    ``<|endoftext|>`` from Qwen3-Embedding, the tokens those models pool.
    """
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def final_hidden_hook(bridge: TransformerBridge) -> str:
    """The hook whose value is HuggingFace's ``last_hidden_state``.

    Pre-norm models (ModernBERT and every decoder here) normalise once more
    after the last block. Reading the last residual instead gives embeddings
    that look plausible and are wrong.
    """
    if bridge.cfg.architecture in POST_NORM_ENCODERS:
        return f"blocks.{bridge.cfg.n_layers - 1}.hook_resid_post"
    return "ln_final.hook_out"


class BridgeHookMixin:
    """Delegates the hook surface to a wrapped `TransformerBridge`.

    `HookedRootModule.setup()` rewrites hook-point names across every child
    module, which corrupts the registry the bridge builds when it boots --
    names still appear in `hook_dict` but raise KeyError when a hook is
    actually registered. So the rankers do not call it, and take their hook
    surface from the bridge instead.
    """

    _model: "TransformerBridge"

    def _target_device(self):
        """Where this family's inputs have to live.

        Families set `_device` in their own `__init__`; falling back to
        the wrapped model's parameters means a family that forgets to
        still gets its inputs coerced rather than raising deep inside an
        embedding lookup.
        """
        device = getattr(self, "_device", None)
        if device is not None:
            return device
        return next(self._model.parameters()).device

    @property
    def cfg(self):
        return self._model.cfg

    @property
    def hook_dict(self):
        return self._model.hook_dict

    @property
    def hook_points(self):
        return self._model.hook_points

    def hooks(self, *args, **kwargs):
        return self._model.hooks(*args, **kwargs)

    def reset_hooks(self, *args, **kwargs):
        return self._model.reset_hooks(*args, **kwargs)

    def add_hook(self, *args, **kwargs):
        return self._model.add_hook(*args, **kwargs)

    def setup(self) -> None:
        """No-op. The bridge builds its own hook registry when it boots."""

    def run_with_hooks(self, *args, fwd_hooks=(), **kwargs):
        with self._model.hooks(fwd_hooks=list(fwd_hooks)):
            return self.forward(*args, **kwargs)

    @torch.no_grad()
    def run_with_cache(
        self,
        *args,
        names_filter=None,
        return_cache_object: bool = True,
        cache_as_dict: bool = False,
        remove_batch_dim: bool = False,
        **kwargs,
    ):
        """This family's output, plus the bridge's activation cache.

        The cache comes from the bridge rather than from hooks registered
        here. Several of its hook points are gated off by config --
        `hook_result` needs `use_attn_result`, the qkv inputs need
        `use_split_qkv_input` -- and registering one raises instead of
        being skipped, so caching everything by hand fails on every model.
        Others take the nn.Module `(module, args, result)` signature rather
        than `(tensor, hook)`.

        The cost is a second forward pass, because the bridge's own output
        is not this family's score. Correctness first; `BridgeBackbone`
        overrides this with a single-pass version where the score can be
        recovered from the cached residual.
        """
        input_ids, attention_mask, token_type_ids = _unpack(list(args), dict(kwargs))
        input_ids, attention_mask, token_type_ids = to_device(
            self._target_device(), input_ids, attention_mask, token_type_ids
        )
        passthrough = {}
        if attention_mask is not None:
            passthrough["attention_mask"] = attention_mask
        if token_type_ids is not None:
            passthrough["token_type_ids"] = token_type_ids
        _, cache = self._model.run_with_cache(
            input_ids, names_filter=names_filter, **passthrough
        )
        return self.forward(*args, **kwargs), cache


class BridgeBackbone(BridgeHookMixin, nn.Module):
    """A hooked encoder plus whatever head the ranker puts on top."""

    def __init__(self, model_name_or_path: str, device: Optional[str] = None) -> None:
        super().__init__()
        self._device = resolve_device(device)
        self._model = boot_bridge(model_name_or_path, self._device)
        self.model_name_or_path = model_name_or_path
        self.tokenizer = load_tokenizer(model_name_or_path)

    # -- the encoder body, below whatever head the bridge discarded -------

    @property
    def _final_hidden_hook(self) -> str:
        return final_hidden_hook(self._model)

    def encode(self, input_ids, attention_mask=None, token_type_ids=None):
        """Last hidden state, obtained by running the bridge's own forward.

        Calling the underlying HuggingFace module directly would be simpler
        and would produce identical numbers, but the bridge's hooks would
        never fire -- patching would register cleanly and silently do
        nothing. So the hidden state is read off a hook instead: see
        :func:`final_hidden_hook`.

        `token_type_ids` reaches the model only through **kwargs and is
        silently ignored if omitted, which changes every cross-encoder
        score.
        """
        input_ids, attention_mask, token_type_ids = to_device(
            self._target_device(), input_ids, attention_mask, token_type_ids
        )
        captured = {}

        def grab(tensor, hook):
            captured["hidden"] = tensor
            return tensor

        kwargs = {}
        if attention_mask is not None:
            kwargs["attention_mask"] = attention_mask
        if token_type_ids is not None:
            kwargs["token_type_ids"] = token_type_ids

        with self._model.hooks(fwd_hooks=[(self._final_hidden_hook, grab)]):
            self._model(input_ids, return_type=None, **kwargs)
        return captured["hidden"]

    @torch.no_grad()
    def run_with_cache(
        self,
        *args,
        names_filter=None,
        return_cache_object: bool = True,
        cache_as_dict: bool = False,
        remove_batch_dim: bool = False,
        **kwargs,
    ):
        """Score and activations from a single forward pass.

        Delegates the cache to the bridge rather than registering hooks by
        hand: some of its hook points take the nn.Module `(module, args,
        result)` signature rather than TransformerLens's `(tensor, hook)`,
        so registering on all of them by hand raises. The score is then
        computed from the cached final hidden state, which is why this
        costs one pass and not two.
        """
        input_ids, attention_mask, token_type_ids = _unpack(args, kwargs)
        input_ids, attention_mask, token_type_ids = to_device(
            self._target_device(), input_ids, attention_mask, token_type_ids
        )
        passthrough = {}
        if attention_mask is not None:
            passthrough["attention_mask"] = attention_mask
        if token_type_ids is not None:
            passthrough["token_type_ids"] = token_type_ids

        _, cache = self._model.run_with_cache(
            input_ids, names_filter=names_filter, **passthrough
        )
        hidden = cache[self._final_hidden_hook]
        return self.head(hidden, attention_mask), cache

    def head(self, hidden, attention_mask=None):
        """Map the final hidden state to this family's output.

        Takes the mask because pooling needs it; families that read a
        single position, such as a cross-encoder's CLS, ignore it.
        """
        raise NotImplementedError


def to_device(device, *tensors):
    """Move inputs to `device`, passing `None` through.

    Callers tokenise and hand the batch straight over, which works
    whenever the model is on the CPU and fails with "Passed CPU tensor to
    MPS op" the moment it is not. Coercing here rather than at each call
    site means a batch cannot be on the wrong device by omission.
    """
    return tuple(None if tensor is None else tensor.to(device) for tensor in tensors)


def _unpack(args, kwargs):
    """(input_ids, attention_mask, token_type_ids) from either calling style."""
    args = list(args)
    input_ids = kwargs.pop("input_ids", None) or (args.pop(0) if args else None)
    attention_mask = kwargs.pop("attention_mask", None) or (
        args.pop(0) if args else None
    )
    token_type_ids = kwargs.pop("token_type_ids", None) or (
        args.pop(0) if args else None
    )
    return input_ids, attention_mask, token_type_ids


def _matches(name: str, names_filter) -> bool:
    if callable(names_filter):
        return bool(names_filter(name))
    if isinstance(names_filter, str):
        return name == names_filter
    return name in set(names_filter)


__all__ = [
    "BridgeBackbone",
    "boot_bridge",
    "final_hidden_hook",
    "hf_architecture",
    "load_tokenizer",
    "to_device",
]

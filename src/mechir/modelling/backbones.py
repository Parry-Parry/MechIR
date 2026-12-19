"""Backbone loading and pooling.

TransformerLens 4's `TransformerBridge` hosts encoders and decoders alike,
so the dispatch this module used to perform -- mechir's own ported encoders
for BERT-likes, `HookedTransformer` for decoders -- is gone. What is left
is the pooling, and one loader that still reports whether a checkpoint is a
decoder, because the callers key some behaviour off that.
"""

import logging
from typing import Callable, Dict, Optional, Tuple

import torch
from transformer_lens.model_bridge import TransformerBridge
from transformers import AutoModel, AutoModelForCausalLM

from mechir.modelling.bridge import boot_bridge, hf_architecture

logger = logging.getLogger(__name__)

# Architectures TransformerLens hosts as decoder-only transformers. Matched as
# substrings, so the fine-tuned IR variants (Qwen3-Embedding, Qwen3-Reranker,
# gte-Qwen2, RankLLaMA) are covered automatically -- they leave the
# architecture field untouched.
DECODER_ARCHITECTURES = (
    "Qwen3ForCausalLM",
    "Qwen2ForCausalLM",
    "QWenLMHeadModel",
    "LlamaForCausalLM",
    "MistralForCausalLM",
    "GemmaForCausalLM",
    "Gemma2ForCausalLM",
    "Phi3ForCausalLM",
    "GPTNeoXForCausalLM",
    "GPT2LMHeadModel",
)


def _is_decoder(architecture: str) -> bool:
    return any(a.lower() in architecture.lower() for a in DECODER_ARCHITECTURES)


def get_backbone(model_name_or_path: str) -> Tuple[Callable, Callable, bool]:
    """The HuggingFace class for a checkpoint, and whether it is a decoder.

    The hooked class is no longer part of the answer: one bridge hosts
    every architecture. Kept returning a triple so existing callers and
    tests read unchanged.
    """
    architecture = hf_architecture(model_name_or_path)
    decoder = _is_decoder(architecture)
    hf_cls = AutoModelForCausalLM if decoder else AutoModel
    return TransformerBridge, hf_cls, decoder


def load_backbone(model_name_or_path: str, official_name: str, device, **kwargs):
    """Boot the bridge and return it with the source model.

    `enable_compatibility_mode` is deliberately not called. It restores
    HookedTransformer's weight processing -- folded LayerNorm, centred
    writing weights -- and diagnostic work wants activations that match the
    source model, which is what the bridge gives by default. The old
    decoder path passed fold_ln=False for the same reason.
    """
    _, hf_cls, is_decoder = get_backbone(model_name_or_path)
    hf_model = hf_cls.from_pretrained(model_name_or_path).eval().to(device)
    bridge = boot_bridge(model_name_or_path, device, **kwargs)
    return bridge, hf_model, is_decoder


def _pool_cls(x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    return x[:, 0, :]


def _pool_mean(x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Mean over non-padding positions.

    Averaging over padding, as this previously did, makes the score depend
    on how far the batch happened to be padded: the same document scores
    differently at ``max_length=180`` and ``max_length=220``. Masking is
    also what the encoder bi-encoders this wraps -- TAS-B and friends --
    actually do, so the unmasked version did not reproduce the source model.

    The mask is optional only so that unpadded single sequences still work;
    omitting it when the batch *is* padded reintroduces the bug.
    """
    if mask is None:
        return x.mean(dim=1)

    # Device as well as dtype: the model moves its own copy of the inputs to
    # cfg.device, but the mask reaching the pooler is the caller's, so on MPS
    # or CUDA `x` is on the accelerator while `mask` is still on the CPU.
    mask = mask.unsqueeze(-1).to(device=x.device, dtype=x.dtype)
    return (x * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)


def _pool_last(x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Final non-padding token, as used by decoder bi-encoders.

    The mask is required for correctness on padded batches: with right
    padding the last real token sits at a different index in every row.
    """
    if mask is None:
        return x[:, -1, :]
    # See _pool_mean: `last` indexes `x`, so it has to live on x's device.
    last = mask.to(x.device).sum(dim=1) - 1
    return x[torch.arange(x.shape[0], device=x.device), last]


POOLING: Dict[str, Callable] = {
    "cls": _pool_cls,
    "mean": _pool_mean,
    "last": _pool_last,
}

__all__ = [
    "POOLING",
    "DECODER_ARCHITECTURES",
    "get_backbone",
    "hf_architecture",
    "load_backbone",
]

"""Loading the reader side of a pipeline.

The reader is a hooked decoder. Everything `mechir.rag` asks of it is
satisfied by a `TransformerBridge`: `cfg.n_layers`, `run_with_hooks` over
`blocks.N.attn.hook_pattern`, a tokenizer, and parameters to read a
device from.

This exists because `HookedTransformer.from_pretrained` was the way to
build one and TransformerLens 4 removed it. Twelve experiment scripts
called it directly, so the replacement lives here once rather than
twelve times.
"""

from typing import List, Optional

import torch
from transformer_lens.model_bridge import TransformerBridge

from mechir.util import resolve_device, resolve_dtype


def load_reader(
    model_name: str,
    device: Optional[str] = None,
    dtype: Optional[torch.dtype] = None,
    **kwargs,
):
    """A hooked decoder to read a retrieved context.

    `dtype` defaults to `resolve_dtype()`, which is float32 unless
    `MECHIR_DTYPE` says otherwise. That default matters: the ablation
    metrics are differences of log probabilities, and float16 costs more
    precision than the effects being measured can spare. It is passed at
    boot rather than cast afterwards, because `.to(float32)` on weights
    already rounded to float16 keeps the rounded values.

    `kwargs` reach `TransformerBridge.boot_transformers`, which is how a
    checkpoint sweep selects a revision -- `checkpoint_value=step` or
    `revision="step1000"`.
    """
    reader = TransformerBridge.boot_transformers(
        model_name,
        device=resolve_device(device),
        dtype=dtype or resolve_dtype(),
        **kwargs,
    )
    reader.eval()
    return reader


def pattern_hook_names(reader, layer: Optional[int] = None) -> List[str]:
    """Names of the attention-pattern hooks to edit, in one layer or all.

    Raises if the reader would ignore the edit. Where the bridge delegates
    attention to HuggingFace (GPT-Neo, for one) the hook fires after the
    pattern has been used, so every ablation would measure an effect of zero.
    """
    layers = range(reader.cfg.n_layers) if layer is None else [layer]
    for index in layers:
        attention = reader.blocks[index].attn
        if attention.hook_fires_post_hoc("hook_pattern"):
            raise ValueError(
                f"{reader.cfg.architecture} does not support editing attention "
                "patterns: TransformerLens delegates its attention to "
                "HuggingFace, which discards the edit"
            )
    return [f"blocks.{index}.attn.hook_pattern" for index in layers]


__all__ = ["load_reader", "pattern_hook_names"]

"""TransformerBridge adapter for the ModernBERT encoder.

TransformerLens ships an adapter for the ModernBERT *decoder* but not for the
encoder, which is what current embedding, reranking and late-interaction
checkpoints are built on. This one maps the bare encoder body, so a single
mapping serves every task head: each ranker family already owns its own head.
"""

from typing import Any, Tuple

import torch.nn as nn
from transformer_lens.factories.architecture_adapter_factory import (
    SUPPORTED_ARCHITECTURES,
    ArchitectureAdapterFactory,
)
from transformer_lens.model_bridge.architecture_adapter import ArchitectureAdapter
from transformer_lens.model_bridge.generalized_components import (
    BlockBridge,
    EmbeddingBridge,
    JointQKVPositionEmbeddingsAttentionBridge,
    LinearBridge,
    NormalizationBridge,
    RotaryEmbeddingBridge,
)

#: Architectures a ModernBERT encoder checkpoint may declare. The body is
#: loaded through ``AutoModel`` whichever one it is.
MODERNBERT_ARCHITECTURES: Tuple[str, ...] = (
    "ModernBertModel",
    "ModernBertForMaskedLM",
    "ModernBertForSequenceClassification",
)


def split_fused_qkv(attention: nn.Module) -> Tuple[nn.Linear, nn.Linear, nn.Linear]:
    """Split ModernBERT's fused ``Wqkv`` into separate q, k and v projections."""
    fused = attention.Wqkv
    weights = fused.weight.detach().chunk(3, dim=0)
    biases = (None,) * 3 if fused.bias is None else fused.bias.detach().chunk(3, dim=0)
    projections = []
    for weight, bias in zip(weights, biases, strict=True):
        projection = nn.Linear(
            weight.shape[1], weight.shape[0], bias=bias is not None, device="meta"
        )
        projection.weight = nn.Parameter(weight.clone())
        if bias is not None:
            projection.bias = nn.Parameter(bias.clone())
        projections.append(projection)
    q, k, v = projections
    return q, k, v


class ModernBertArchitectureAdapter(ArchitectureAdapter):
    """Maps ``ModernBertModel`` onto TransformerLens hook names."""

    supports_generation: bool = False
    # Layer 0's attention norm is Identity, so neither folding a LayerNorm
    # into every sublayer nor centring the weights that write to the residual
    # stream is valid.
    supports_fold_ln = False
    supports_center_writing_weights = False

    def __init__(self, cfg: Any) -> None:
        super().__init__(cfg)
        self.cfg.normalization_type = "LN"
        self.cfg.uses_rms_norm = False
        self.cfg.final_rms = False
        self.cfg.positional_embedding_type = "rotary"
        self.cfg.gated_mlp = False  # fused GLU: Wi carries both halves
        self.cfg.attn_only = False
        self.cfg.attention_dir = "bidirectional"

        self.weight_processing_conversions = {}
        self.component_mapping = {
            "embed": EmbeddingBridge(name="embeddings.tok_embeddings"),
            "embed_ln": self._layer_norm("embeddings.norm"),
            "rotary_emb": RotaryEmbeddingBridge(name="rotary_emb"),
            "blocks": BlockBridge(
                name="layers",
                config=self.cfg,
                submodules={
                    "ln1": self._layer_norm("attn_norm"),
                    "attn": JointQKVPositionEmbeddingsAttentionBridge(
                        name="attn",
                        config=self.cfg,
                        split_qkv_matrix=split_fused_qkv,
                        submodules={
                            "qkv": LinearBridge(name="Wqkv"),
                            "o": LinearBridge(name="Wo"),
                        },
                    ),
                    "ln2": self._layer_norm("mlp_norm"),
                    "mlp": self._ungated_mlp(up="Wi", down="Wo"),
                },
            ),
            "ln_final": self._layer_norm("final_norm"),
        }

    def _layer_norm(self, name: str) -> NormalizationBridge:
        return NormalizationBridge(
            name=name, config=self.cfg, use_native_layernorm_autograd=True
        )


def is_modernbert(architecture: str) -> bool:
    """Whether a checkpoint's declared architecture is a ModernBERT encoder."""
    return architecture in MODERNBERT_ARCHITECTURES


def register_modernbert() -> None:
    """Make the bridge able to boot ModernBERT encoders.

    ``register_adapter`` alone is not enough: TransformerLens picks the
    architecture by looking in ``SUPPORTED_ARCHITECTURES``, which that method
    does not update. ``setdefault`` leaves an upstream adapter in charge if
    one is ever added.
    """
    for architecture in MODERNBERT_ARCHITECTURES:
        adapter = SUPPORTED_ARCHITECTURES.setdefault(
            architecture, ModernBertArchitectureAdapter
        )
        ArchitectureAdapterFactory.register_adapter(architecture, adapter)


__all__ = [
    "MODERNBERT_ARCHITECTURES",
    "ModernBertArchitectureAdapter",
    "is_modernbert",
    "register_modernbert",
    "split_fused_qkv",
]

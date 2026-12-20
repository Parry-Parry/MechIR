import logging
from typing import Callable, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification

from mechir.modelling.backbones import POOLING
from mechir.modelling.bridge import BridgeBackbone, hf_architecture
from mechir.modelling.modernbert import is_modernbert
from mechir.modelling.patched import PatchedMixin
from mechir.util import linear_rank_function

logger = logging.getLogger(__name__)


class Cat(BridgeBackbone, PatchedMixin):
    """Cross-encoder: one relevance score per query/document pair.

    The bridge loads the checkpoint as a masked LM and drops the pooler and
    classifier, so both are taken from the HuggingFace checkpoint and
    applied here. Encoder weights are bit-identical either way; scores
    reproduce the HuggingFace reference to ~1e-6.
    """

    def __init__(
        self,
        model_name_or_path: str,
        num_labels: int = 2,
        tokenizer=None,
        special_token: str = "a",
        softmax_output: bool = False,
        return_cache: bool = False,
        device: Optional[str] = None,
    ) -> None:
        super().__init__(model_name_or_path, device=device)
        if tokenizer is not None:
            self.tokenizer = tokenizer
        self.num_labels = num_labels
        self.special_token = special_token
        self.softmax_output = softmax_output
        self._return_cache = return_cache

        hf = (
            AutoModelForSequenceClassification.from_pretrained(model_name_or_path)
            .eval()
            .to(self._device)
        )
        self._pooler = getattr(getattr(hf, "bert", hf), "pooler", None)
        self._classifier = hf.classifier
        # ModernBERT pools by mean or CLS, then applies a dense/act/norm head.
        self._prediction_head, self._pooling = None, POOLING["cls"]
        if is_modernbert(hf_architecture(model_name_or_path)):
            self._prediction_head = hf.head
            self._pooling = POOLING[hf.config.classifier_pooling]

        # Without a trained head the classifier is randomly initialised and
        # every score is noise. Warn rather than raise: a bare encoder is
        # still useful for exercising the plumbing.
        architectures = getattr(hf.config, "architectures", None) or []
        if not any("SequenceClassification" in a for a in architectures):
            logger.warning(
                "%s declares architectures=%s, not a *ForSequenceClassification "
                "model. Its classification head is randomly initialised and "
                "scores are not meaningful. Use a trained cross-encoder, e.g. "
                "cross-encoder/ms-marco-MiniLM-L-6-v2.",
                model_name_or_path,
                architectures,
            )

    def head(self, hidden, attention_mask=None):
        """Pool, then apply the trained head the bridge dropped."""
        pooled = self._pooling(hidden, attention_mask)
        if self._prediction_head is not None:
            pooled = self._prediction_head(pooled)
        elif self._pooler is not None:
            pooled = torch.tanh(self._pooler.dense(pooled))
        logits = self._classifier(pooled)
        if self.softmax_output:
            return F.log_softmax(logits, dim=-1)[:, 0]
        return logits[:, 0]

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        return self.head(
            self.encode(input_ids, attention_mask, token_type_ids), attention_mask
        )

    # `forward` already reduces to one score per item, so the identity
    # `PatchedMixin._patch_score` is correct and patching is inherited.

    @torch.no_grad()
    def score(self, sequences: dict, cache=False, cache_as_dict=False):
        # token_type_ids marks the query/document split. Dropping it changes
        # the score of every cross-encoder, and the bridge accepts it only
        # through **kwargs, so it has to be passed explicitly.
        token_type_ids = sequences.get("token_type_ids")
        if cache:
            return self.run_with_cache(
                sequences["input_ids"],
                sequences["attention_mask"],
                token_type_ids,
                cache_as_dict=cache_as_dict,
            )
        logits = self.forward(
            sequences["input_ids"], sequences["attention_mask"], token_type_ids
        )
        return logits, None

    @torch.no_grad()
    def patch(
        self,
        sequences: dict,
        sequences_p: dict = None,
        patch_type: str = "block_all",
        layer_head_list: Sequence[Tuple[int, int]] = (),
        patching_metric: Callable = linear_rank_function,
        perturbed_sequences: dict = None,
    ):
        sequences_p = self._require_perturbed(
            sequences_p, perturbed_sequences, "sequences_p", "perturbed_sequences"
        )
        patch_func = self._patch_func(patch_type)
        scores, _ = self.score(sequences)
        scores_p, cache = self.score(sequences_p, cache=True)

        patched_output = patch_func(
            corrupted_tokens=sequences,
            clean_cache=cache,
            patching_metric=patching_metric,
            layer_head_list=layer_head_list,
            scores=scores,
            scores_p=scores_p,
        )
        if self._return_cache:
            return patched_output, cache
        return patched_output, None


__all__ = ["Cat"]

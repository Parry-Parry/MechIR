import logging
from typing import Callable, Dict, Sequence, Tuple, Union

import torch
from jaxtyping import Float

from mechir.modelling._tl_compat import ActivationCache
from mechir.modelling.backbones import POOLING, get_backbone
from mechir.modelling.bridge import BridgeBackbone
from mechir.modelling.patched import PatchedMixin
from mechir.util import batched_dot_product, linear_rank_function

logger = logging.getLogger(__name__)


class Dot(BridgeBackbone, PatchedMixin):
    def __init__(
        self,
        model_name_or_path: str,
        pooling_type: str = "cls",
        tokenizer=None,
        special_token: str = "a",
        return_cache: bool = False,
    ) -> None:
        if pooling_type not in POOLING:
            raise ValueError(
                f"unknown pooling_type {pooling_type!r}; expected one of "
                f"{sorted(POOLING)}"
            )
        super().__init__(model_name_or_path)
        if tokenizer is not None:
            self.tokenizer = tokenizer
        self.special_token = special_token
        _, _, self._is_decoder = get_backbone(model_name_or_path)
        self._pooling_type = pooling_type
        self._pooling = POOLING[pooling_type]
        self._return_cache = return_cache

    def forward(
        self,
        input_ids: Float[torch.Tensor, "batch seq"],
        attention_mask: Float[torch.Tensor, "batch seq"],
        token_type_ids: Float[torch.Tensor, "batch seq"] = None,
    ):
        hidden = self.encode(input_ids, attention_mask, token_type_ids)
        return self.head(hidden, attention_mask)

    def head(self, hidden, attention_mask=None):
        """Pooling is this family's head; the bridge supplies no other."""
        return self._pooling(hidden, attention_mask)

    def _patch_score(
        self,
        patched_output: Float[torch.Tensor, "batch d_model"],
        reps_q: Float[torch.Tensor, "batch d_model"] = None,
        **context,
    ) -> torch.Tensor:
        """Score patched document embeddings against the query embeddings.

        The per-family scoring seam of :class:`~mechir.modelling.patched.PatchedMixin`.
        A bi-encoder's ``forward`` returns pooled document embeddings rather
        than a score, so the relevance score only exists once they are
        contracted with the query side.
        """
        if reps_q is None:
            raise TypeError(
                "Dot patching needs reps_q, the pooled query embeddings. "
                "Call patch(), which supplies them."
            )
        return batched_dot_product(reps_q, patched_output)

    def run_with_cache(
        self,
        *model_args,
        return_cache_object: bool = True,
        cache_as_dict: bool = False,
        remove_batch_dim: bool = False,
        **kwargs,
    ) -> Tuple[
        Float[torch.Tensor, "batch pos d_vocab"],
        Union[ActivationCache, Dict[str, torch.Tensor]],
    ]:
        """Wrapper around run_with_cache in HookedRootModule. If return_cache_object is True, this will return an ActivationCache object, with a bunch of useful HookedTransformer specific methods, otherwise it will return a dictionary of activations as in HookedRootModule. This function was copied directly from HookedTransformer."""
        out, cache_dict = super().run_with_cache(
            *model_args, remove_batch_dim=remove_batch_dim, **kwargs
        )
        if return_cache_object:
            if not cache_as_dict:
                cache = ActivationCache(
                    cache_dict, self, has_batch_dim=not remove_batch_dim
                )
            return out, cache
        else:
            return out, None

    @torch.no_grad()
    def score(
        self,
        queries: dict,
        documents: dict,
        reps_q=None,
        cache=False,
        cache_as_dict=False,
    ):
        if reps_q is None:
            reps_q = self.forward(queries["input_ids"], queries["attention_mask"])
        if cache:
            reps_d, cache_d = self.run_with_cache(
                documents["input_ids"],
                documents["attention_mask"],
                cache_as_dict=cache_as_dict,
            )
            return batched_dot_product(reps_q, reps_d), reps_q, reps_d, cache_d
        reps_d = self.forward(documents["input_ids"], documents["attention_mask"])
        return batched_dot_product(reps_q, reps_d), reps_q, reps_d, None

    @torch.no_grad()
    def patch(
        self,
        queries: dict,
        documents: dict,
        documents_p: dict = None,
        patch_type: str = "block_all",
        layer_head_list: Sequence[Tuple[int, int]] = (),
        patching_metric: Callable = linear_rank_function,
        perturbed_documents: dict = None,
    ):
        documents_p = self._require_perturbed(
            documents_p, perturbed_documents, "documents_p", "perturbed_documents"
        )
        patch_func = self._patch_func(patch_type)
        scores, reps_q, _, _ = self.score(queries, documents)
        scores_p, _, _, cache_d = self.score(
            queries, documents_p, cache=True, reps_q=reps_q
        )

        patching_kwargs = {
            "corrupted_tokens": documents,
            "clean_cache": cache_d,
            "reps_q": reps_q,
            "patching_metric": patching_metric,
            "layer_head_list": layer_head_list,
            "scores": scores,
            "scores_p": scores_p,
        }

        patched_output = patch_func(**patching_kwargs)
        if self._return_cache:
            return patched_output, cache_d
        return patched_output, None  # PatchingOutput(output, scores, scores_p)

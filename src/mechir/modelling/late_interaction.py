"""ColBERT-style late interaction.

:class:`~mechir.Dot` pools each sequence to one vector and scores with a dot
product, so the query/document interaction happens after all the token
detail has been averaged away. Late interaction keeps the token matrices and
scores with MaxSim: every *query* token picks its best-matching *document*
token, and those per-query-token maxima are summed.

That asymmetry is the whole content of the operator, and getting it backwards
is easy because the similarity matrix is square whenever the query and the
document happen to be padded to the same length. See :func:`maxsim`.

A real ColBERT checkpoint is more than an encoder and that operator, and the
rest of it is not optional:

* **The projection.** ColBERT scores in a 128-dimensional projected space,
  not the encoder's 768. The weight lives beside the encoder as a bare
  ``linear.weight`` while the encoder sits under a ``bert.`` prefix, so
  ``AutoModel.from_pretrained`` loads the encoder, discards the projection as
  an unexpected key, and hands back a model that runs and scores and is
  wrong. :func:`load_projection` reads it directly from the checkpoint.
* **Markers.** ``[unused0]`` on queries, ``[unused1]`` on documents, so the
  same text encodes differently depending on which side it is on.
* **Query augmentation.** Queries are padded with ``[MASK]`` rather than
  ``[PAD]``, and those positions are attended to and scored -- they are
  learned query expansion, not padding.
* **Punctuation.** Document punctuation attends but is excluded from MaxSim.

:meth:`LateInteraction.encode_queries` and
:meth:`LateInteraction.encode_documents` apply the last three. A plain
tokenizer batch still works and is still a coherent late-interaction model,
it is just not ColBERT.
"""

import json
import logging
import string
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import EntryNotFoundError
from jaxtyping import Float, Int
from transformers import AutoTokenizer

from mechir.modelling._tl_compat import ActivationCache, HookedRootModule
from mechir.modelling.backbones import load_backbone
from mechir.modelling.bridge import BridgeHookMixin, final_hidden_hook, to_device
from mechir.modelling.patched import PatchedMixin
from mechir.util import linear_rank_function, resolve_device

logger = logging.getLogger(__name__)

#: Similarity written over padding document tokens before the max. Finite --
#: ``-inf`` would make an all-padding document's score NaN once multiplied by
#: a zero query mask -- but far below any real cosine or dot product.
MASKED_SIMILARITY = -1e4

#: Where ColBERT checkpoints keep the projection that follows the encoder.
PROJECTION_WEIGHT_NAME = "linear.weight"

#: Marker tokens ColBERT prepends to distinguish a query from a document.
#: BERT's reserved unused vocabulary slots, as in the reference
#: implementation -- ``[unused0]`` for queries, ``[unused1]`` for documents.
QUERY_MARKER = "[unused0]"
DOCUMENT_MARKER = "[unused1]"

#: Where checkpoints keep the projection, in the order they are tried:
#: PyLate's separate dense module, then beside the encoder as ColBERT does.
PROJECTION_FILES = (
    "1_Dense/model.safetensors",
    "model.safetensors",
    "pytorch_model.bin",
)


@dataclass(frozen=True)
class EncodingConvention:
    """How a checkpoint expects its queries and documents to be tokenised.

    The defaults are ColBERTv2's. Checkpoints trained with PyLate publish
    their own in ``config_sentence_transformers.json``.
    """

    query_marker: str = QUERY_MARKER
    document_marker: str = DOCUMENT_MARKER
    query_length: int = 32
    document_length: int = 180
    expand_queries: bool = True


def _checkpoint_file(model_name_or_path: str, filename: str) -> Optional[Path]:
    """Local path to one of a checkpoint's files, or ``None`` if absent."""
    if Path(model_name_or_path).is_dir():
        local = Path(model_name_or_path) / filename
        return local if local.is_file() else None
    try:
        return Path(hf_hub_download(model_name_or_path, filename))
    except EntryNotFoundError:
        return None


def load_convention(model_name_or_path: str) -> EncodingConvention:
    """The checkpoint's published convention, or ColBERTv2's if it has none."""
    path = _checkpoint_file(model_name_or_path, "config_sentence_transformers.json")
    config = json.loads(path.read_text()) if path else {}
    if "query_prefix" not in config:
        return EncodingConvention()
    return EncodingConvention(
        query_marker=config["query_prefix"],
        document_marker=config["document_prefix"],
        query_length=config["query_length"],
        document_length=config["document_length"],
        expand_queries=config.get("do_query_expansion", True),
    )


def load_projection(model_name_or_path: str) -> Optional[torch.Tensor]:
    """Return a checkpoint's late-interaction projection, if it has one.

    ColBERT is an encoder *plus* a linear projection down to a small
    embedding width (128 in the released checkpoints), and MaxSim is defined
    in that projected space. The projection is a trained weight, not a
    detail: scoring in the encoder's own 768-dimensional space is a different
    model that nobody trained.

    It needs loading by hand because it does not survive `AutoModel`.
    `colbert-ir/colbertv2.0` stores the encoder under a ``bert.`` prefix and
    the projection beside it as a bare ``linear.weight``, so
    ``AutoModel.from_pretrained`` takes the encoder, silently drops the
    projection as an unexpected key, and returns something that runs and
    scores and is wrong.
    """
    for filename in PROJECTION_FILES:
        candidate = _checkpoint_file(model_name_or_path, filename)
        if candidate is None:
            continue
        try:
            if candidate.suffix == ".safetensors":
                from safetensors.torch import load_file

                state = load_file(str(candidate))
            else:
                state = torch.load(str(candidate), map_location="cpu")
        except Exception:
            logger.warning(
                "Could not read %s while looking for a projection", candidate
            )
            continue

        weight = state.get(PROJECTION_WEIGHT_NAME)
        if weight is not None:
            return weight.detach().clone()

    return None


def maxsim(
    reps_q: Float[torch.Tensor, "batch q_len d_model"],
    reps_d: Float[torch.Tensor, "batch d_len d_model"],
    mask_q: Optional[Float[torch.Tensor, "batch q_len"]] = None,
    mask_d: Optional[Float[torch.Tensor, "batch d_len"]] = None,
) -> Float[torch.Tensor, "batch"]:  # noqa: F821
    """Score document token matrices against query token matrices by MaxSim.

    The reduction is ``similarity.max(-1).values.sum(-1)``: the max runs over
    the *last* axis of ``(batch, q_len, d_len)``, which is the document
    tokens, and the sum then runs over the query tokens.

    Notes
    -----
    Reducing the other way round -- ``max`` over query tokens, ``sum`` over
    document tokens -- is a different operator that grows without bound in
    the document length, because a longer document contributes more summands
    rather than more candidates for the same number of maxima. It is not a
    relevance score: it ranks long documents above short ones regardless of
    content. ``test/unit/test_late_interaction.py`` pins the orientation.

    Both masks are optional only so that unpadded single sequences still
    work. Omitting one when the batch *is* padded makes the score depend on
    the padding length.
    """
    if reps_d.dim() != 3:
        raise ValueError(
            f"reps_d must be (batch, d_len, d_model); got shape {tuple(reps_d.shape)}"
        )
    if reps_q.dim() != 3:
        raise ValueError(
            f"reps_q must be (batch, q_len, d_model); got shape {tuple(reps_q.shape)}"
        )

    reps_q = reps_q.to(reps_d.device)
    similarity = reps_q @ reps_d.transpose(-1, -2)

    if mask_d is not None:
        # Masks index the activations, so they have to share their device:
        # the model moves its own copy of the inputs to cfg.device while the
        # mask reaching here is still the caller's. See backbones._pool_mean.
        keep_d = mask_d.to(similarity.device).bool().unsqueeze(1)
        similarity = similarity.masked_fill(~keep_d, MASKED_SIMILARITY)

    # Max over document tokens, leaving one best match per query token.
    per_query_token = similarity.max(dim=-1).values

    if mask_d is not None:
        # A row that is entirely padding has no token to match against, so
        # it scores 0 rather than q_len * MASKED_SIMILARITY.
        per_query_token = per_query_token.masked_fill(
            ~keep_d.squeeze(1).any(dim=-1, keepdim=True), 0.0
        )

    if mask_q is not None:
        per_query_token = per_query_token * mask_q.to(
            device=per_query_token.device, dtype=per_query_token.dtype
        )

    # Sum over query tokens.
    return per_query_token.sum(dim=-1)


class LateInteraction(BridgeHookMixin, HookedRootModule, PatchedMixin):
    """A hooked late-interaction (ColBERT-style) ranker.

    A single-stack encoder whose ``forward`` returns token embeddings rather
    than a pooled vector or a score, scored with :func:`maxsim`.
    """

    def __init__(
        self,
        model_name_or_path: str,
        tokenizer=None,
        normalize: bool = True,
        project: bool = True,
        special_token: str = "a",
        return_cache: bool = False,
    ) -> None:
        super().__init__()
        self.tokenizer = (
            AutoTokenizer.from_pretrained(model_name_or_path)
            if tokenizer is None
            else tokenizer
        )
        self.special_token = special_token
        self.convention = load_convention(model_name_or_path)
        self._device = resolve_device()
        self.model_name_or_path = model_name_or_path

        self._model, self.__hf_model, self._is_decoder = load_backbone(
            model_name_or_path, self.model_name_or_path, self._device
        )

        self._normalize = normalize
        self._return_cache = return_cache

        projection = load_projection(model_name_or_path) if project else None
        if projection is not None:
            d_model = self._model.cfg.d_model
            if projection.shape[1] != d_model:
                raise ValueError(
                    f"{model_name_or_path!r} has a {tuple(projection.shape)} "
                    f"projection, which does not contract with the encoder's "
                    f"d_model of {d_model}"
                )
            projection = projection.to(self._device)
            logger.info(
                "Loaded a %d -> %d late-interaction projection from %r",
                d_model,
                projection.shape[0],
                model_name_or_path,
            )
        # Registered as a buffer so `.to()` moves it with the model and it
        # shows up in the state dict, but it is not a parameter: nothing here
        # trains.
        self.register_buffer("projection", projection, persistent=False)

        # No setup(): HookedRootModule.setup() walks every child module and
        # rewrites hook-point names, which corrupts the registry the bridge
        # built when it booted -- hooks then resolve by hook_dict lookup but
        # raise KeyError when actually registered. The bridge owns its hooks.

    @property
    def dim(self) -> int:
        """Width MaxSim is computed in."""
        if self.projection is None:
            return self._model.cfg.d_model
        return self.projection.shape[0]

    def _marker_id(self, marker: str) -> Optional[int]:
        """Vocabulary id for a ColBERT marker, or ``None`` if absent."""
        token_id = self.tokenizer.convert_tokens_to_ids(marker)
        if token_id is None or token_id == self.tokenizer.unk_token_id:
            return None
        return token_id

    def encode_queries(
        self,
        queries: Sequence[str],
        max_length: Optional[int] = None,
    ) -> Dict[str, torch.Tensor]:
        """Tokenise queries the way ColBERT does.

        Two conventions, both of which change the score:

        **A query marker.** ``[unused0]`` is prepended so the encoder knows
        which side of the interaction it is encoding. The same text scores
        differently as a query and as a document, by design.

        **Query augmentation.** The query is padded to ``max_length`` with
        ``[MASK]`` rather than ``[PAD]``, and those positions are *attended
        to and scored*. This is not padding that happens to be mask-shaped:
        ColBERT uses it as learned query expansion, so each `[MASK]` picks up
        a term the query did not state and contributes its own MaxSim
        summand. Masking them out -- which is what a normal tokenizer batch
        does -- removes the expansion and lowers every score.

        Both follow the checkpoint's :class:`EncodingConvention`: PyLate
        checkpoints use their own markers, and may be trained without
        augmentation, in which case padding stays masked out.

        ``max_length`` defaults to the length the checkpoint was trained at.
        The result is usable directly as the ``queries`` argument to
        :meth:`score` and :meth:`patch`.
        """
        max_length = max_length or self.convention.query_length
        marker = self._marker_id(self.convention.query_marker)
        if marker is None:
            logger.warning(
                "%r has no %s in its vocabulary; encoding queries without a "
                "marker, which is not what ColBERT was trained on",
                self.model_name_or_path,
                self.convention.query_marker,
            )
        texts = list(queries)
        encoded = self.tokenizer(
            texts,
            return_tensors="pt",
            padding="max_length",
            max_length=max_length,
            truncation=True,
            add_special_tokens=True,
        )
        input_ids = encoded["input_ids"]
        attention_mask = encoded["attention_mask"]
        if marker is not None:
            input_ids, attention_mask = self._insert_marker(
                input_ids, attention_mask, marker
            )

        if not self.convention.expand_queries:
            return {
                "input_ids": input_ids.to(self._device),
                "attention_mask": attention_mask.to(self._device),
            }

        mask_token_id = self.tokenizer.mask_token_id
        if mask_token_id is None:
            raise ValueError(
                f"{self.model_name_or_path!r} has no mask token, so ColBERT's "
                "query augmentation cannot be applied"
            )
        # Fill the padding region, computed *after* the marker shift so the
        # displaced token is not mistaken for padding.
        input_ids = input_ids.masked_fill(attention_mask == 0, mask_token_id)

        return {
            "input_ids": input_ids.to(self._device),
            # All ones on purpose: the [MASK] positions are the expansion.
            "attention_mask": torch.ones_like(input_ids).to(self._device),
        }

    def encode_documents(
        self,
        documents: Sequence[str],
        max_length: Optional[int] = None,
    ) -> Dict[str, torch.Tensor]:
        """Tokenise documents the way ColBERT does.

        Prepends the ``[unused1]`` document marker, and returns a
        ``scoring_mask`` that excludes padding *and* punctuation. Punctuation
        tokens still attend -- they carry real syntactic information for the
        encoder -- but contribute no MaxSim summand, because a query term
        matching a full stop is not evidence of relevance.
        """
        max_length = max_length or self.convention.document_length
        marker = self._marker_id(self.convention.document_marker)
        if marker is None:
            logger.warning(
                "%r has no %s in its vocabulary; encoding documents without "
                "a marker, which is not what ColBERT was trained on",
                self.model_name_or_path,
                self.convention.document_marker,
            )
        encoded = self.tokenizer(
            list(documents),
            return_tensors="pt",
            padding="max_length",
            max_length=max_length,
            truncation=True,
            add_special_tokens=True,
        )
        input_ids = encoded["input_ids"]
        attention_mask = encoded["attention_mask"]
        if marker is not None:
            input_ids, attention_mask = self._insert_marker(
                input_ids, attention_mask, marker
            )

        scoring_mask = attention_mask.clone()
        for token_id in self._punctuation_ids():
            scoring_mask = scoring_mask.masked_fill(input_ids == token_id, 0)

        return {
            "input_ids": input_ids.to(self._device),
            "attention_mask": attention_mask.to(self._device),
            "scoring_mask": scoring_mask.to(self._device),
        }

    def _insert_marker(
        self,
        input_ids: Int[torch.Tensor, "batch seq"],
        attention_mask: Int[torch.Tensor, "batch seq"],
        marker: int,
    ) -> Tuple[Int[torch.Tensor, "batch seq"], Int[torch.Tensor, "batch seq"]]:
        """Insert ``marker`` at position 1, just after ``[CLS]``.

        A genuine insert: everything from position 1 shifts right and the
        final token falls off the end, which keeps the sequence length -- and
        so every hook shape -- unchanged. Writing the marker *over* position 1
        instead would be a one-line change and would silently delete the
        document's first content word, so the cost here is that `max_length`
        buys one token less of text than it looks like, which is the same
        thing ColBERT's own tokenizer does.
        """
        if input_ids.shape[1] < 2:
            return input_ids, attention_mask

        markers = torch.full_like(input_ids[:, :1], marker)
        shifted_ids = torch.cat([input_ids[:, :1], markers, input_ids[:, 1:-1]], dim=1)
        shifted_mask = torch.cat(
            [
                attention_mask[:, :1],
                torch.ones_like(attention_mask[:, :1]),
                attention_mask[:, 1:-1],
            ],
            dim=1,
        )
        return shifted_ids, shifted_mask

    def _punctuation_ids(self) -> Tuple[int, ...]:
        """Vocabulary ids of single-character punctuation tokens."""
        ids = []
        for symbol in string.punctuation:
            token_id = self.tokenizer.convert_tokens_to_ids(symbol)
            if token_id is not None and token_id != self.tokenizer.unk_token_id:
                ids.append(token_id)
        return tuple(sorted(set(ids)))

    def forward(
        self,
        input_ids: Float[torch.Tensor, "batch seq"],
        attention_mask: Float[torch.Tensor, "batch seq"],
        token_type_ids: Float[torch.Tensor, "batch seq"] = None,
    ) -> Float[torch.Tensor, "batch seq dim"]:
        """Token embeddings for one sequence batch -- no pooling.

        Padding positions are left in place; they are excluded at scoring
        time, where the masks are in scope.

        The projection, when the checkpoint has one, is applied here rather
        than at scoring time, so that it sits downstream of every hook the
        patching drivers write to. A patch on `resid_post` therefore
        propagates through the projection exactly as it does in an unpatched
        run, which is the only way the patched score is comparable.
        """
        # The bridge exposes no return_type that yields hidden states, and
        # calling the underlying HuggingFace module directly would bypass
        # its hooks -- patching would register and silently do nothing. So
        # the hidden state is read off a hook during the bridge's own forward.
        input_ids, attention_mask, token_type_ids = to_device(
            self._device, input_ids, attention_mask, token_type_ids
        )
        captured = {}

        def _grab(tensor, hook):
            captured["hidden"] = tensor
            return tensor

        passthrough = {"attention_mask": attention_mask}
        if token_type_ids is not None:
            passthrough["token_type_ids"] = token_type_ids
        with self._model.hooks(fwd_hooks=[(final_hidden_hook(self._model), _grab)]):
            self._model(input_ids, return_type=None, **passthrough)
        model_output = captured["hidden"]
        if self.projection is not None:
            # `nn.Linear` stores its weight as (out, in) and contracts on the
            # right, so the transpose is what maps d_model -> d_proj. No bias:
            # ColBERT's projection has none.
            model_output = model_output @ self.projection.T
        # Normalise after projecting, not before: ColBERT's cosine MaxSim is
        # over unit vectors in the projected space, and normalising first
        # would not leave them unit afterwards.
        if self._normalize:
            return F.normalize(model_output, p=2, dim=-1)
        return model_output

    def _patch_score(
        self,
        patched_output: Float[torch.Tensor, "batch d_len d_model"],
        reps_q: Float[torch.Tensor, "batch q_len d_model"] = None,
        mask_q: Float[torch.Tensor, "batch q_len"] = None,
        mask_d: Float[torch.Tensor, "batch d_len"] = None,
        **context,
    ) -> torch.Tensor:
        """Score a patched document token matrix against the query tokens.

        The per-family scoring seam of
        :class:`~mechir.modelling.patched.PatchedMixin`. ``forward`` returns
        token embeddings, so -- as for :class:`~mechir.Dot` -- the relevance
        score only exists once they meet the query side; unlike ``Dot`` the
        contraction is MaxSim over tokens rather than a dot product over one
        pooled vector.
        """
        if reps_q is None:
            raise TypeError(
                "LateInteraction patching needs reps_q, the query token "
                "embeddings. Call patch(), which supplies them."
            )
        return maxsim(reps_q, patched_output, mask_q, mask_d)

    def run_with_cache(
        self,
        *model_args,
        return_cache_object: bool = True,
        cache_as_dict: bool = False,
        remove_batch_dim: bool = False,
        **kwargs,
    ) -> Tuple[
        Float[torch.Tensor, "batch seq d_model"],
        Union[ActivationCache, Dict[str, torch.Tensor]],
    ]:
        """``HookedRootModule.run_with_cache``, wrapping the cache as needed.

        Mirrors :meth:`mechir.Dot.run_with_cache`: an
        :class:`~transformer_lens.ActivationCache.ActivationCache` by
        default, so the patching drivers can index it by hook name.
        """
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
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[ActivationCache]]:
        """MaxSim scores for a batch of query/document pairs.

        Returns ``(scores, reps_q, reps_d, cache_d)``, as
        :meth:`mechir.Dot.score` does; ``cache_d`` is ``None`` unless
        ``cache`` is set.
        """
        if reps_q is None:
            reps_q = self.forward(queries["input_ids"], queries["attention_mask"])
        # Attending and being scored are different things in ColBERT: a
        # document's punctuation tokens attend normally but are excluded from
        # MaxSim. `encode_documents` supplies "scoring_mask" for that; a plain
        # tokenizer batch has no such key and the attention mask is correct.
        mask_q = queries.get("scoring_mask", queries["attention_mask"])
        mask_d = documents.get("scoring_mask", documents["attention_mask"])

        if cache:
            reps_d, cache_d = self.run_with_cache(
                documents["input_ids"],
                documents["attention_mask"],
                cache_as_dict=cache_as_dict,
            )
            return maxsim(reps_q, reps_d, mask_q, mask_d), reps_q, reps_d, cache_d
        reps_d = self.forward(documents["input_ids"], documents["attention_mask"])
        return maxsim(reps_q, reps_d, mask_q, mask_d), reps_q, reps_d, None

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
        """Activation-patch the document side and score every patched run."""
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
            # The masks ride along to _patch_score: MaxSim over a padded
            # token matrix needs them, and only `patch` has them in scope.
            # They must be the ones `score` uses, or patched runs and the
            # baselines they are compared with count different tokens.
            "mask_q": queries.get("scoring_mask", queries["attention_mask"]),
            "mask_d": documents.get("scoring_mask", documents["attention_mask"]),
            "patching_metric": patching_metric,
            "layer_head_list": layer_head_list,
            "scores": scores,
            "scores_p": scores_p,
        }

        patched_output = patch_func(**patching_kwargs)
        if self._return_cache:
            return patched_output, cache_d
        return patched_output, None


__all__ = ["MASKED_SIMILARITY", "LateInteraction", "maxsim"]

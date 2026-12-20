# Upgrading TransformerLens

`pyproject.toml` pins `transformer_lens>=4.5,<5`. The port has landed; this
page records what it cost, what it dropped, and the measurements that say
it was numerically safe. The 2.x-era reasoning is kept below because the
hazards it names are still live.

Measured by booting the real ranker checkpoints in throwaway environments,
not by reading release notes: TransformerLens 4.2.0 on 14 October 2026 and
4.3.0 on 31 October. Upstream coverage is the thing most likely to change,
so re-measure before acting -- the spike is three `boot_transformers`
calls.

## Status: mostly unblocked as of 4.3.0

Re-measured against **TransformerLens 4.3.0 / transformers 5.22.1 / torch
2.15.0** on 31 October 2026, booting the real checkpoints. The 4.2.0
measurements below it are kept because the change between the two releases
is the point.

| Ranker | Checkpoint | 4.2.0 | 4.3.0 |
|---|---|---|---|
| `MonoT5` | `castorini/monot5-base-msmarco` | boots, 1435 hooks | boots, 1435 hooks |
| `Cat` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | `AttributeError: no attribute 'cls'` | **boots, 321 hooks** |
| `Dot` | `sebastian-hofstaetter/distilbert-dot-tas_b-...` | `ValueError: unsupported architecture` | still fails (dropped) |

The cross-encoder blocker is gone upstream. What remains is narrower than
"bi-encoders do not work":

| Architecture | 4.3.0 |
|---|---|
| BERT cross-encoder | boots, 621 hooks |
| BERT **bi-encoder** (`sentence-transformers/msmarco-bert-base-dot-v5`) | boots, 621 hooks |
| T5 (`MonoT5`, `RankT5`) | boots, 1435 hooks |
| Decoders (`pythia-70m`, `Qwen2-1.5B-Instruct`) | boot, 345 / 1611 hooks |
| **DistilBERT** | unsupported |
| **ELECTRA** | unsupported |

A BERT bi-encoder boots, so `Dot` is not blocked as a family -- only the
DistilBERT checkpoint it happens to default to.

**Hook names are compatible.** `blocks.N.attn.hook_z`, `hook_pattern`,
`hook_q/k/v`, `hook_result`, `hook_attn_scores` all exist on the bridge
with TL2 spellings, so `PatchedMixin` and `hook_names.py` port unchanged.

## Measured: interp results do not change

The question that matters for a port is whether anything we have already
measured would move. It does not. Same checkpoint, same inputs, head
patching on every head, TL2 `mechir` against the TL 4.3.0 bridge:

| | heads | max abs difference | relative to spread | ranking |
|---|---|---|---|---|
| `Cat` cross-encoder | 72 | 1.04e-05 | 1.4e-06 | identical, all 72 |
| `Dot` BERT bi-encoder | 144 | 1.22e-04 | 5.2e-05 | top-10 identical |

Forward passes agree exactly as well: `Cat` scores 10.4309 / -11.2097 /
8.1141 under HuggingFace, TL2 and the bridge alike, and per-hook
activations (`hook_z`, `hook_pattern`) match to 1.4e-06.

`Dot`'s full 144-head ranking is not bit-identical: 13 heads change rank,
by at most two positions. The score gap between any reordered pair is
3.05e-05, smaller than the 1.22e-04 difference between the stacks, so that
is tie-breaking between heads whose effects are indistinguishable rather
than disagreement.

So the port is numerically safe. Anything that moves after it is ours.

## Three hazards that cost time, recorded so they do not again

**The bridge silently loads a cross-encoder as a masked LM.** For
`cross-encoder/ms-marco-MiniLM-L-6-v2`, `original_model` is a
`BertForMaskedLM` and `forward` returns vocabulary logits of shape
`(batch, pos, 30522)`, not the single relevance score. 101 of the
checkpoint's 105 tensors load bit-identically; the four that do not are
`bert.pooler.dense.{weight,bias}` and `classifier.{weight,bias}` -- exactly
the head that makes it a ranker.

This is worse than 4.2's behaviour, which failed loudly looking for an MLM
head. 4.3 succeeds and gives plausible hook data from a model that cannot
rank. Re-attaching the pooler and classifier from the HuggingFace
checkpoint reproduces the true score to 9.5e-07, so the fix is small --
but it has to be deliberate, and `mechir` should own that head rather than
hoping the bridge supplies it.

**`token_type_ids` are silently droppable.** `TransformerBridge.forward`
names `input` and `attention_mask` but reaches everything else through
`**kwargs`. Omitting `token_type_ids` for a cross-encoder costs no error
and produces activations that differ from TL2 by up to 141% of their
magnitude -- which reads exactly like a real finding about the port. Pass
them explicitly.

**transformers 5 honours the checkpoint's dtype, so a bare
`from_pretrained` is not float32.** Pythia ships `torch_dtype: float16`,
and transformers 4 ignored it while 5 respects it. Loading a reference
model without an explicit `dtype` therefore gives float16 silently, which
costs over a nat on a log-probability and much more on a difference of
two of them -- enough to look like a bug in whatever you are comparing
against. `mechir.rag.load_reader` boots in float32 unless `MECHIR_DTYPE`
says otherwise; pass `dtype=` explicitly anywhere else.

Converting after the fact does not help: `.to(torch.float32)` on weights
already rounded to float16 keeps the rounded values.

**`bridge.hooks(...)` did not capture; `run_with_cache` did.** The hook
names resolve and the context manager raises nothing, but the cache came
back empty. Use `run_with_cache` for capture.

## Where the port stands

**Done.** Every ranker family runs on `TransformerBridge`. The vendored
`HookedEncoder`/`HookedEncoderDecoder` path and `modelling/architectures/`
are deleted rather than ported -- upstream covers BERT and T5, so most of
that directory had nothing left to do.

The shape of the refactor: `modelling/bridge.py` holds `BridgeHookMixin`,
which delegates the hook surface to a wrapped bridge, and
`BridgeBackbone`, which adds the encoder body plus a `head` seam for
whatever the bridge discarded. Each family implements `head`.
`PatchedMixin` and `hook_names.py` needed only a prefix change, because
the bridge keeps TL2 hook spellings.

Suite on 4.3: 557 passed, 21 skipped. `test/acceptance/test_tl4_matches_tl2_baseline.py`
pins the numbers in the table above against activations frozen on TL 2.17
before that path was deleted, so a future regression against the old
implementation is still detectable even though the old implementation is
gone. Those baselines cannot be regenerated.

### Found after the port, fixed in 0.5.0

Three defects the original measurements did not cover, because they patched
BERT models by whole head only:

* **Pre-norm models skipped their final norm.** The hidden state was read off
  the last residual stream. That is `last_hidden_state` for BERT, but
  decoders normalise once more, so `Dot` on Qwen3-Embedding returned vectors
  with a mean cosine of 0.86 to the correct ones. Any `Dot` or
  `LateInteraction` result from a decoder checkpoint on 0.4.0 needs rerunning.
* **The bridge's tokenizer drops special tokens**, including the
  `<|endoftext|>` that Qwen3-Embedding pools and ModernBERT's `[CLS]` and
  `[SEP]`. `Dot` and `Cat` now load the checkpoint's own. BERT was unaffected.
* **`hook_pattern` edits are discarded on BERT and T5.** TransformerLens
  delegates those models' attention to HuggingFace and fires the hook after
  the pattern has been used. The `pattern` plane of every `head_by_pos` map
  was therefore zero on 0.4.0. Patterns are now patched through `hook_z`,
  which matches TransformerLens 2 to about 1e-4. `mechir.rag` ablations raise
  on a reader that would ignore them.

### Breaking: DistilBERT and ELECTRA are dropped

Taken, not deferred. The 4.3 bridge ships `Bert`, `Roberta` and
`ModernBertDecoder` adapters and no DistilBERT or ELECTRA, so the
checkpoints cannot be booted at all -- this is upstream coverage, not a
mechir limitation, and nothing in the refactor can work around it.

What it cost concretely: the `Dot` integration row over Vaswani was
TAS-B, a DistilBERT bi-encoder. It is now
`sentence-transformers/msmarco-bert-base-dot-v5`, measured and recorded in
that test's docstring. `Dot` as a family is unaffected -- only those two
architectures.

To reproduce TAS-B results, use the `legacy/tl2` branch, which stays on
TransformerLens 2; see the README.

Reversing it means writing the adapters, here (as `modelling/modernbert.py`
does for ModernBERT) or upstream. Nothing in mechir
needs to change if that happens; the family already works on BERT.

### Three further gaps, for the record

* **`enable_compatibility_mode()` is deliberately not called.** It
  restores folded LayerNorm and TL2-equivalent numerics, but the
  diagnostic work wants activations that match the source model rather
  than TL2's transform of it.
* **`run_with_cache` delegates to the bridge** rather than registering
  hooks by hand. Some hook points are gated off by config
  (`hook_result` needs `use_attn_result`) and registering one raises
  instead of being skipped; others take the nn.Module
  `(module, args, result)` signature rather than `(tensor, hook)`.
* **`HookedRootModule.setup()` must not be called on a bridge-backed
  model.** It rewrites hook-point names across every child and corrupts
  the registry the bridge built -- names still appear in `hook_dict` but
  raise `KeyError` on registration. `BridgeHookMixin.setup` is a no-op
  for this reason.

## What 4.0 removed

The names still appear in `transformer_lens/__init__.py` as stubs that raise
`ImportError` with a migration pointer, so the failure is a clear message
rather than a bare `AttributeError`. The ones mechir imports:

| Removed | Replacement |
|---|---|
| `HookedTransformer` | `TransformerBridge.boot_transformers(name)`, then `enable_compatibility_mode()` for equivalent numerics |
| `HookedEncoder` | `TransformerBridge.boot_transformers(name)` on a BERT model |
| `HookedEncoderDecoder` | `TransformerBridge.boot_transformers(name)` on a T5 model |
| `HookedTransformerConfig` | `TransformerBridgeConfig` |
| `loading_from_pretrained` | names and aliases moved to `transformer_lens.supported_models`; config derivation is internal to the bridge adapters |
| `utils` | `transformer_lens.utilities`, same names |
| `components` | gone entirely |

`HookedRootModule` and `HookPoint` are explicitly **kept** and remain the
supported way to hook an arbitrary `nn.Module`, which is what every mechir
ranker is built on. `ActivationCache` and `FactoredMatrix` are still
top-level. `HookedSAETransformer`, `HookedSAE` and `HookedSAEConfig` are gone.

## It is a whole-stack migration

TransformerLens 4.2 requires:

    transformers>=5.9.0
    torch>=2.6

mechir pins `transformers>=4.40,<5`, because 2.x reaches into internals that
transformers 5.0 reorganised — against transformers 5 every
`HookedTransformer` test fails with `'GPTNeoXConfig' object has no attribute
'rotary_pct'`. The two bounds are a matched pair: 4 *forces* transformers 5
and 2 *forbids* it, so there is no intermediate state and the port has to land
as one change.

`numpy<2` and `pyarrow<21` exist only because 2.x caps numpy below 2 (and
pyarrow>=21 needs numpy>=2 at runtime without declaring it). 4.x does not cap
numpy, so both pins can be dropped — as part of the same change.

## It was a whole-stack migration

The pins moved as one change, as predicted: `transformer_lens>=4.3,<5` and
`transformers>=5.9,<6` are a matched pair, and the `numpy<2` / `pyarrow<21`
caps are gone with 2.x.

One extra casualty worth knowing about: `prajjwal1/bert-tiny`, used as a
cheap test fixture, has no `model_type` in its config and transformers 5
rejects it. Replaced with `google/bert_uncased_L-2_H-128_A-2`.

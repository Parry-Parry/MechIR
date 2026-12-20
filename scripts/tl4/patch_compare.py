"""Head-patching results under TL2 (mechir) and TL4 (bridge).

Same clean/corrupted pair, same head, same hook. Patch z from the clean run
into the corrupted run and record the score. If the two stacks disagree the
question is whether that is the stack or the harness, so the forward passes
are checked first -- a score mismatch before any patching means the inputs
differ, not the patching.

    python patch_compare.py tl2 <out.json>
    python patch_compare.py tl4 <out.json>
"""

import json
import sys

import torch

CK = "cross-encoder/ms-marco-MiniLM-L-6-v2"
CLEAN = ("what is a cat", "A cat is a small domesticated carnivorous mammal.")
CORRUPT = ("what is a cat", "A dog is a small domesticated carnivorous mammal.")


def run_tl2():
    from mechir import Cat

    m = Cat(CK)
    tok = m.tokenizer
    enc_c = tok([CLEAN[0]], [CLEAN[1]], return_tensors="pt")
    enc_p = tok([CORRUPT[0]], [CORRUPT[1]], return_tensors="pt")

    with torch.no_grad():
        s_clean, cache = m.score(dict(enc_c), cache=True)
        s_corrupt, _ = m.score(dict(enc_p))

    n_layers = m._model.cfg.n_layers
    n_heads = m._model.cfg.n_heads
    patched = {}
    for layer in range(n_layers):
        name = f"_model.blocks.{layer}.attn.hook_z"
        clean_z = cache[name]
        for head in range(n_heads):

            def hook(z, hook, _h=head, _c=clean_z):
                z[:, :, _h, :] = _c[:, :, _h, :].to(z.device, z.dtype)
                return z

            with torch.no_grad():
                out = m.run_with_hooks(
                    enc_p["input_ids"],
                    attention_mask=enc_p["attention_mask"],
                    token_type_ids=enc_p.get("token_type_ids"),
                    fwd_hooks=[(name, hook)],
                )
            m.reset_hooks()
            patched[f"L{layer}H{head}"] = float(out.flatten()[0])
    return {
        "stack": "tl2",
        "clean": float(s_clean.flatten()[0]),
        "corrupt": float(s_corrupt.flatten()[0]),
        "patched": patched,
    }


def run_tl4():
    from transformer_lens.model_bridge import TransformerBridge
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(CK)
    hf = AutoModelForSequenceClassification.from_pretrained(CK).eval()
    bridge = TransformerBridge.boot_transformers(CK, device="cpu")
    body = bridge.original_model.bert

    enc_c = tok([CLEAN[0]], [CLEAN[1]], return_tensors="pt")
    enc_p = tok([CORRUPT[0]], [CORRUPT[1]], return_tensors="pt")

    def score(enc):
        """Bridge encoder, then the pooler and classifier the bridge drops."""
        hidden = body(
            input_ids=enc["input_ids"],
            attention_mask=enc["attention_mask"],
            token_type_ids=enc["token_type_ids"],
        ).last_hidden_state
        pooled = torch.tanh(hf.bert.pooler.dense(hidden[:, 0]))
        return float(hf.classifier(pooled).flatten()[0])

    with torch.no_grad():
        _, cache = bridge.run_with_cache(
            enc_c["input_ids"],
            attention_mask=enc_c["attention_mask"],
            token_type_ids=enc_c["token_type_ids"],
        )
        s_clean = score(enc_c)
        s_corrupt = score(enc_p)

    n_layers = len([k for k in cache.keys() if k.endswith("attn.hook_z")])
    n_heads = cache["blocks.0.attn.hook_z"].shape[2]
    patched = {}
    for layer in range(n_layers):
        name = f"blocks.{layer}.attn.hook_z"
        clean_z = cache[name]
        for head in range(n_heads):

            def hook(z, hook, _h=head, _c=clean_z):
                z[:, :, _h, :] = _c[:, :, _h, :].to(z.device, z.dtype)
                return z

            with torch.no_grad():
                with bridge.hooks(fwd_hooks=[(name, hook)]):
                    patched[f"L{layer}H{head}"] = score(enc_p)
    return {
        "stack": "tl4",
        "clean": s_clean,
        "corrupt": s_corrupt,
        "patched": patched,
    }


if __name__ == "__main__":
    mode, out_path = sys.argv[1], sys.argv[2]
    data = run_tl2() if mode == "tl2" else run_tl4()
    with open(out_path, "w") as handle:
        json.dump(data, handle, indent=2)
    print(
        f"WROTE {out_path} [{data['stack']}] clean={data['clean']:.4f} "
        f"corrupt={data['corrupt']:.4f} heads={len(data['patched'])}"
    )

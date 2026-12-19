"""Head patching for the Dot bi-encoder, TL2 vs TL4. Score is q.d over mean-pooled embeddings."""

import json
import sys

import torch

CK = "sentence-transformers/msmarco-bert-base-dot-v5"
Q = "what is a cat"
D_CLEAN = "A cat is a small domesticated carnivorous mammal."
D_CORR = "A dog is a small domesticated carnivorous mammal."


def meanpool(h, m):
    m = m.unsqueeze(-1).float()
    return (h * m).sum(1) / m.sum(1).clamp(min=1e-9)


def run(mode):
    if mode == "tl2":
        from mechir import Dot

        m = Dot(CK, pooling_type="mean")
        tok = m.tokenizer

        def enc(t):
            return tok([t], return_tensors="pt")

        qe, ce, pe = enc(Q), enc(D_CLEAN), enc(D_CORR)
        with torch.no_grad():
            reps_q = m.forward(
                qe["input_ids"], qe["attention_mask"], qe.get("token_type_ids")
            )
            _, cache = m.run_with_cache(
                ce["input_ids"],
                attention_mask=ce["attention_mask"],
                token_type_ids=ce.get("token_type_ids"),
            )
            clean = float(
                (
                    reps_q
                    * m.forward(
                        ce["input_ids"], ce["attention_mask"], ce.get("token_type_ids")
                    )
                ).sum()
            )
            corrupt = float(
                (
                    reps_q
                    * m.forward(
                        pe["input_ids"], pe["attention_mask"], pe.get("token_type_ids")
                    )
                ).sum()
            )
        nl = m._model.cfg.n_layers
        nh = m._model.cfg.n_heads
        pref = "_model."

        def patched_score(layer, head):
            name = f"{pref}blocks.{layer}.attn.hook_z"
            cz = cache[name]

            def hook(z, hook, _h=head, _c=cz):
                z[:, :, _h, :] = _c[:, :, _h, :].to(z.device, z.dtype)
                return z

            with torch.no_grad():
                out = m.run_with_hooks(
                    pe["input_ids"],
                    attention_mask=pe["attention_mask"],
                    token_type_ids=pe.get("token_type_ids"),
                    fwd_hooks=[(name, hook)],
                )
            m.reset_hooks()
            return float((reps_q * out).sum())
    else:
        from transformer_lens.model_bridge import TransformerBridge
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(CK)
        b = TransformerBridge.boot_transformers(CK, device="cpu")
        body = getattr(b.original_model, "bert", b.original_model)

        def enc(t):
            return tok([t], return_tensors="pt")

        qe, ce, pe = enc(Q), enc(D_CLEAN), enc(D_CORR)

        def emb(e):
            h = body(
                input_ids=e["input_ids"],
                attention_mask=e["attention_mask"],
                token_type_ids=e.get("token_type_ids"),
            ).last_hidden_state
            return meanpool(h, e["attention_mask"])

        with torch.no_grad():
            reps_q = emb(qe)
            _, cache = b.run_with_cache(
                ce["input_ids"],
                attention_mask=ce["attention_mask"],
                token_type_ids=ce.get("token_type_ids"),
            )
            clean = float((reps_q * emb(ce)).sum())
            corrupt = float((reps_q * emb(pe)).sum())
        nl = len([k for k in cache.keys() if k.endswith("attn.hook_z")])
        nh = cache["blocks.0.attn.hook_z"].shape[2]

        def patched_score(layer, head):
            name = f"blocks.{layer}.attn.hook_z"
            cz = cache[name]

            def hook(z, hook, _h=head, _c=cz):
                z[:, :, _h, :] = _c[:, :, _h, :].to(z.device, z.dtype)
                return z

            with torch.no_grad():
                with b.hooks(fwd_hooks=[(name, hook)]):
                    return float((reps_q * emb(pe)).sum())

    out = {
        f"L{layer_i}H{h}": patched_score(layer_i, h)
        for layer_i in range(nl)
        for h in range(nh)
    }
    return {"stack": mode, "clean": clean, "corrupt": corrupt, "patched": out}


mode, path = sys.argv[1], sys.argv[2]
d = run(mode)
json.dump(d, open(path, "w"), indent=2)
print(
    f"WROTE [{d['stack']}] clean={d['clean']:.4f} corrupt={d['corrupt']:.4f} heads={len(d['patched'])}"
)

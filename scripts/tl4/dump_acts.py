import sys

import numpy as np
import torch

CK = "cross-encoder/ms-marco-MiniLM-L-6-v2"
PAIRS = [
    ("what is a cat", "A cat is a small domesticated carnivorous mammal."),
    ("what is a cat", "The Treaty of Versailles was signed in 1919."),
    ("capital of france", "Paris is the capital and largest city of France."),
    ("capital of france", "Bananas are a tropical fruit grown in warm climates."),
]
mode, out = sys.argv[1], sys.argv[2]
if mode == "tl2":
    from mechir import Cat

    m = Cat(CK)
    tok = m.tokenizer
    enc = tok(
        [q for q, _ in PAIRS],
        [d for _, d in PAIRS],
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=256,
    )
    with torch.no_grad():
        scores, cache = m.score(dict(enc), cache=True)
    d = {
        k.replace("_model.", ""): v.detach().float().cpu().numpy()
        for k, v in cache.items()
        if "hook_z" in k or "hook_pattern" in k
    }
    d["__scores__"] = scores.detach().flatten().float().cpu().numpy()
else:
    from transformer_lens.model_bridge import TransformerBridge
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(CK)
    b = TransformerBridge.boot_transformers(CK, device="cpu")
    enc = tok(
        [q for q, _ in PAIRS],
        [d for _, d in PAIRS],
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=256,
    )
    with torch.no_grad():
        _, cache = b.run_with_cache(
            enc["input_ids"],
            attention_mask=enc["attention_mask"],
            token_type_ids=enc["token_type_ids"],
        )
    d = {
        k: cache[k].detach().float().cpu().numpy()
        for k in cache.keys()
        if "hook_z" in k or "hook_pattern" in k
    }
    d["__scores__"] = np.zeros(1)
np.savez(out, **d)
print(
    f"WROTE {out}: {len([k for k in d if 'hook_z' in k])} z, {len([k for k in d if 'pattern' in k])} pattern"
)

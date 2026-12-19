"""Re-measure the TransformerLens 4 blockers against 4.3.0.

docs/upgrading.md recorded these against 4.2.0 on 14 October 2026. The
decision point is upstream architecture coverage, so the only thing worth
doing first is booting the same three checkpoints again.
"""

from importlib.metadata import version

CHECKPOINTS = [
    ("MonoT5", "castorini/monot5-base-msmarco"),
    ("Cat", "cross-encoder/ms-marco-MiniLM-L-6-v2"),
    ("Dot", "sebastian-hofstaetter/distilbert-dot-tas_b-b256-msmarco"),
]

for pkg in ("transformer_lens", "transformers", "torch"):
    try:
        print(f"{pkg}=={version(pkg)}")
    except Exception:
        print(f"{pkg} missing")

from transformer_lens.model_bridge import TransformerBridge  # noqa: E402

try:
    supported = TransformerBridge.list_supported_models()
    print(f"list_supported_models: {len(supported)} entries")
except Exception as exc:
    print(f"list_supported_models failed: {type(exc).__name__}: {exc}")

for name, ckpt in CHECKPOINTS:
    try:
        bridge = TransformerBridge.boot_transformers(ckpt, device="cpu")
        hooks = len(list(bridge.hook_dict))
        print(f"{name:8s} {ckpt}\n    BOOTS, {hooks} hook points")
    except Exception as exc:
        msg = str(exc).split("\n")[0][:160]
        print(f"{name:8s} {ckpt}\n    FAILS {type(exc).__name__}: {msg}")

import os
from typing import Optional

import torch
from torch import Tensor


def resolve_device(preference: Optional[str] = None) -> str:
    """Pick the accelerator to run on, preferring CUDA, then Apple MPS, then CPU.

    Notes
    -----
    On Apple silicon MPS shares the machine's unified memory with everything
    else, so it buys speed, not headroom. Two large readers resident at once
    will still exhaust RAM -- run them one at a time.
    """
    choice = preference or os.environ.get("MECHIR_DEVICE")
    if choice:
        return choice
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def resolve_dtype(preference: Optional[str] = None):
    """Pick the weight dtype to load a reader in, defaulting to float32.

    Notes
    -----
    Half precision halves the weight footprint, which is what makes the
    larger readers fit, and for the Pythia suite it is the training
    precision rather than a quantisation step. It is not free here: these
    experiments read *differences* between log probabilities, and float16
    carries roughly three decimal digits, so an effect of order 0.01 nats
    on a log probability of order 10 is at the precision floor. Check any
    near-zero quantity against a float32 run before believing it.
    """
    names = {
        "float32": torch.float32,
        "fp32": torch.float32,
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
    }
    choice = (preference or os.environ.get("MECHIR_DTYPE") or "float32").lower()
    if choice not in names:
        raise ValueError(f"Unknown dtype {choice!r}; expected one of {sorted(names)}")
    return names[choice]


def batched_dot_product(a: Tensor, b: Tensor):
    """Calculating the dot product between two tensors a and b."""
    return (a * b).sum(dim=-1)


def linear_rank_function(
    patch_score: Tensor,
    score: Tensor,
    score_p: Tensor,
    eps: float = 1e-8,
) -> Tensor:
    """Normalised recovery of the perturbed score by a patched component.

    Returns 0 where the component recovers none of the perturbation's effect
    and 1 where it recovers all of it.

    Notes
    -----
    The denominator ``score_p - score`` is zero whenever the perturbation
    leaves the score untouched, which happens routinely: a perturbation
    beyond the truncation window, a no-op perturbation, or a degenerate
    scoring head. Dividing by it yielded NaN, and because NaN propagates
    through the ``.mean()`` in the patching loops a single affected batch
    item poisoned the entire patch map.

    Those entries are reported as 0, which reads correctly: if the
    perturbation changed nothing, no component can have recovered anything.
    """
    delta = score_p - score
    numerator = patch_score - score
    return torch.where(
        delta.abs() < eps,
        torch.zeros_like(numerator),
        numerator / torch.where(delta.abs() < eps, torch.ones_like(delta), delta),
    )


def seed_everything(seed=42):
    import random

    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


def is_pyterrier_availible():
    try:
        import pyterrier as pt

        return True
    except ImportError:
        return False


def is_ir_axioms_availible():
    try:
        import ir_axioms

        return True
    except ImportError:
        return False


def is_ir_datasets_availible():
    try:
        import ir_datasets

        return True
    except ImportError:
        return False


def is_sae_lens_availible():
    try:
        import sae_lens

        return True
    except ImportError:
        return False


def load_json(file: str):
    import gzip
    import json

    if file.endswith(".json"):
        with open(file, "r") as f:
            return json.load(f)
    elif file.endswith(".jsonl"):
        with open(file, "r") as f:
            return [json.loads(line) for line in f]
    elif file.endswith(".json.gz"):
        with gzip.open(file, "rt") as f:
            return json.load(f)
    elif file.endswith(".jsonl.gz"):
        with gzip.open(file, "rt") as f:
            return [json.loads(line) for line in f]
    else:
        raise ValueError(f"Unknown file type for {file}")


def save_json(data, file: str):
    import gzip
    import json

    """
    Save data to a JSON or JSONL file (optionally compressed with gzip).

    Parameters:
    data (dict or list): The data to save. Must be a list for JSONL files.
    file (str): The path to the file to save.

    Raises:
    ValueError: If the file extension is not recognized.
    """
    if file.endswith(".json"):
        with open(file, "w") as f:
            json.dump(data, f)
    elif file.endswith(".jsonl"):
        with open(file, "w") as f:
            for item in data:
                f.write(json.dumps(item) + "\n")
    elif file.endswith(".json.gz"):
        with gzip.open(file, "wt") as f:
            json.dump(data, f)
    elif file.endswith(".jsonl.gz"):
        with gzip.open(file, "wt") as f:
            for item in data:
                f.write(json.dumps(item) + "\n")
    else:
        raise ValueError(f"Unknown file type for {file}")


def activation_cache_to_disk(activation_cache, path):
    cache_dict = activation_cache.cache_dict
    has_batch_dim = activation_cache.has_batch_dim

    cache_dict = {k: v.cpu().numpy().tolist() for k, v in cache_dict.items()}
    out = {
        "cache_dict": cache_dict,
        "has_batch_dim": has_batch_dim,
    }
    save_json(out, path)


def disk_to_activation_cache(path, model):
    from transformer_lens import ActivationCache

    data = load_json(path)
    cache_dict = {k: torch.tensor(v) for k, v in data["cache_dict"].items()}
    has_batch_dim = data["has_batch_dim"]
    return ActivationCache(cache_dict, model, has_batch_dim)

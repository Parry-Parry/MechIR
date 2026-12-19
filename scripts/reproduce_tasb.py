"""Reproduce the released TAS-B head-patching maps and compare them.

Reruns head patching on the query-document pairs stored in ``data/topk`` and
compares the result with the maps stored in ``data/patching``, both of which
were produced for the MechIR paper (ECIR 2025). Needs no index and no
MS MARCO download: the pairs already carry their text.

    uv run python scripts/reproduce_tasb.py TFC1 out/

Like ``patch_by_rel.py``, which wrote the stored maps, each relevance grade is
batched separately, and a map is the mean over batch means. The batch size is
therefore part of the result and should stay at 256. ``--micro-batch`` only
controls memory: micro-batch maps are recombined, weighted by size, into the
same 256-item means.
"""

import argparse
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch

from mechir import Dot
from mechir.data import DotDataCollator, MechDataset

MODEL = "sebastian-hofstaetter/distilbert-dot-tas_b-b256-msmarco"
PREFIX = f"{MODEL.replace('/', '-')}_bi"
DATA = Path(__file__).resolve().parent.parent / "data"
BATCH_SIZE = 256
GRADES = (3, 2, 1, 0)


def load_pairs(perturbation: str) -> pd.DataFrame:
    """The stored pairs, with the column name ``MechDataset`` expects."""
    path = DATA / "topk" / f"{PREFIX}_{perturbation}_topk_4000.tsv"
    return pd.read_csv(path, sep="\t").rename(columns={"perturbed_text": "perturbed"})


def patch_grade(
    model: Dot, pairs: pd.DataFrame, label: str, micro_batch: int
) -> List[np.ndarray]:
    """One (layer, head) map per 256-item batch."""
    starts = range(0, len(pairs), BATCH_SIZE)
    maps = []
    for index, start in enumerate(starts, start=1):
        maps.append(patch_batch(model, pairs[start : start + BATCH_SIZE], micro_batch))
        print(f"{label}: batch {index}/{len(starts)}", flush=True)
    return maps


def patch_batch(model: Dot, pairs: pd.DataFrame, micro_batch: int) -> np.ndarray:
    """The (layer, head) map averaged over ``pairs``."""
    loader = torch.utils.data.DataLoader(
        MechDataset(pairs.reset_index(drop=True), pre_perturbed=True),
        batch_size=micro_batch,
        collate_fn=DotDataCollator(model.tokenizer, pre_perturbed=True),
    )
    maps, sizes = [], []
    for batch in loader:
        heads, _ = model.patch(
            batch["queries"],
            batch["documents"],
            batch["perturbed_documents"],
            patch_type="head_all",
        )
        maps.append(heads.cpu().numpy())
        sizes.append(len(batch["documents"]["input_ids"]))
    return np.average(maps, axis=0, weights=sizes)


def compare(name: str, ours: np.ndarray, stored: np.ndarray) -> None:
    """Print how closely a rerun map agrees with the stored one."""
    correlation = np.corrcoef(ours.ravel(), stored.ravel())[0, 1]
    top = [set(np.argsort(-m.ravel())[:10]) for m in (ours, stored)]
    print(
        f"{name}: max abs diff {np.abs(ours - stored).max():.2e}, "
        f"pearson {correlation:.6f}, top-10 heads shared {len(top[0] & top[1])}/10",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("perturbation", choices=("TFC1", "TDC"))
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--micro-batch", type=int, default=32)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    model = Dot(MODEL)
    pairs = load_pairs(args.perturbation)
    per_batch: Dict[str, List[np.ndarray]] = {"all": []}
    for grade in GRADES:
        graded = pairs[pairs.relevance == grade]
        maps = patch_grade(model, graded, f"grade {grade}", args.micro_batch)
        per_batch[f"rel_{grade}"] = maps
        per_batch["all"] += maps
        report(args, f"rel_{grade}", maps)
    report(args, "all", per_batch["all"])


def report(args: argparse.Namespace, name: str, maps: List[np.ndarray]) -> None:
    """Save the mean map and compare it with the stored one."""
    ours = np.mean(maps, axis=0)
    filename = f"{PREFIX}_{args.perturbation}_4000_patch_head_{name}.npy"
    np.save(args.out_dir / filename, ours)
    compare(name, ours, np.load(DATA / "patching" / filename))


if __name__ == "__main__":
    main()

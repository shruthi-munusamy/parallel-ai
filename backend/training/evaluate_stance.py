"""
Evaluate the active stance checkpoint on a labeled split.

What the fine-tuned model has seen:
  training             FEVER train + VitaminC train
  early stopping and   FEVER dev + VitaminC validation
  checkpoint selection
FEVER's test split is unlabeled, so the only labeled data the model never saw
is VitaminC test. Validation scores are slightly optimistic because the best
checkpoint was picked on them.

One deterministic forward pass per example: no MC dropout, and no temperature,
which cannot change the argmax.

Usage:
    python -m backend.training.evaluate_stance --source vitaminc --split test
    python -m backend.training.evaluate_stance --source combined --split validation --n 1000
"""

import argparse
import hashlib
import json
import logging
import math
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score

from backend.config import config
from backend.models.stance_detector import StanceDetector, _LABEL_ALIASES

logger = logging.getLogger(__name__)

REPO = Path(__file__).resolve().parent.parent.parent
RESULTS_DIR = REPO / "data" / "stance_eval"
CACHE_DIR = REPO / "logs" / "logit_cache"  # logs/ is gitignored

# Dataset label ids from train_stance.LABEL2ID.
_DATASET_LABELS = {0: "REFUTES", 1: "NOT ENOUGH INFO", 2: "SUPPORTS"}

# (source, split) -> the dataset's own split name. None = unlabeled.
_SPLIT_NAMES = {
    ("fever", "validation"): "dev",
    ("fever", "test"): None,
    ("vitaminc", "validation"): "validation",
    ("vitaminc", "test"): "test",
}


def load_examples(source: str, split: str, n: int | None = None, seed: int = 42) -> list[dict]:
    """
    Labeled examples in train_stance's schema, shuffled with `seed`, first `n`.

    source="combined" concatenates FEVER then VitaminC before shuffling, exactly
    as train_stance.py and the original calibration run built their validation
    set, so --source combined --split validation --n 1000 reproduces that slice.
    """
    from datasets import concatenate_datasets
    from backend.training.train_stance import load_fever, load_vitaminc

    sources = ["fever", "vitaminc"] if source == "combined" else [source]
    parts = []
    for s in sources:
        name = _SPLIT_NAMES[(s, split)]
        if name is None:
            raise ValueError(f"{s} has no labeled {split} split")
        loader = load_fever if s == "fever" else load_vitaminc
        parts.append(loader(splits=(name,))[0])

    combined = concatenate_datasets(parts).shuffle(seed=seed)
    if n is not None:
        combined = combined.select(range(min(n, len(combined))))
    return combined.to_list()


def collect_logits(detector: StanceDetector, examples: list[dict], batch_size: int = 32):
    """Raw logits and targets, with targets in the checkpoint's own index order."""
    canonical_to_index = {v: k for k, v in detector.label_map.items()}
    all_logits, all_targets = [], []

    for start in range(0, len(examples), batch_size):
        chunk = examples[start : start + batch_size]
        keep, targets = [], []
        for i, ex in enumerate(chunk):
            canonical = _LABEL_ALIASES[_DATASET_LABELS[ex["label"]].lower()]
            if canonical not in canonical_to_index:
                continue
            targets.append(canonical_to_index[canonical])
            keep.append(i)

        inputs = detector.tokenizer(
            [chunk[i]["premise"][: config.MAX_PREMISE_CHARS] for i in keep],
            [chunk[i]["hypothesis"] for i in keep],
            truncation=True,
            max_length=512,
            padding=True,
            return_tensors="pt",
        ).to(detector.device)

        with torch.no_grad():
            logits = detector.model(**inputs).logits
        all_logits.append(logits.cpu())
        all_targets.extend(targets)

        done = start + len(chunk)
        if done % (batch_size * 50) < batch_size:
            logger.info("  %d/%d examples", done, len(examples))

    return torch.cat(all_logits), torch.tensor(all_targets)


def cached_logits(detector: StanceDetector, source: str, split: str, n: int | None, seed: int = 42):
    """collect_logits over load_examples, cached on disk per checkpoint and slice."""
    weights = Path(detector.checkpoint) / "model.safetensors"
    stamp = f"{weights.stat().st_mtime_ns}" if weights.exists() else detector.checkpoint
    key = hashlib.sha1(f"{detector.checkpoint}|{stamp}|{source}|{split}|{n}|{seed}".encode()).hexdigest()[:16]
    path = CACHE_DIR / f"{source}_{split}_n{n or 'all'}_{key}.pt"
    if path.exists():
        logger.info("Using cached logits %s", path.name)
        saved = torch.load(path)
        return saved["logits"], saved["targets"]

    examples = load_examples(source, split, n, seed)
    logger.info("Scoring %d %s/%s examples", len(examples), source, split)
    logits, targets = collect_logits(detector, examples)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({"logits": logits, "targets": targets}, path)
    return logits, targets


def wilson_interval(correct: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a binomial proportion."""
    if total == 0:
        return (0.0, 0.0)
    p = correct / total
    denom = 1 + z**2 / total
    centre = (p + z**2 / (2 * total)) / denom
    half = z * math.sqrt(p * (1 - p) / total + z**2 / (4 * total**2)) / denom
    return (centre - half, centre + half)


def classification_metrics(logits: torch.Tensor, targets: torch.Tensor, label_map: dict[int, str]) -> dict:
    preds = logits.argmax(dim=-1).numpy()
    y = targets.numpy()
    indices = sorted(label_map)
    correct = int((preds == y).sum())
    lo, hi = wilson_interval(correct, len(y))
    per_class = f1_score(y, preds, labels=indices, average=None, zero_division=0)
    return {
        "n": int(len(y)),
        "accuracy": correct / len(y),
        "accuracy_95ci": [lo, hi],
        "macro_f1": float(f1_score(y, preds, labels=indices, average="macro", zero_division=0)),
        "f1_per_class": {label_map[i]: float(f) for i, f in zip(indices, per_class)},
        "confusion_matrix": {
            "labels": [label_map[i] for i in indices],
            "rows_true_cols_pred": confusion_matrix(y, preds, labels=indices).tolist(),
        },
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate the stance checkpoint on a labeled split.")
    parser.add_argument("--source", choices=["fever", "vitaminc", "combined"], default="vitaminc")
    parser.add_argument("--split", choices=["validation", "test"], default="test")
    parser.add_argument("--n", type=int, default=None, help="first n after shuffling; default all")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None, help="e.g. mps or cuda; default: the detector's own choice")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for noisy in ("httpx", "httpcore", "filelock"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    detector = StanceDetector()
    if args.device:
        detector.model.to(args.device)
        detector.device = args.device
    logits, targets = cached_logits(detector, args.source, args.split, args.n, args.seed)
    metrics = classification_metrics(logits, targets, detector.label_map)
    result = {
        "checkpoint": detector.checkpoint,
        "finetuned": detector.is_finetuned,
        "source": args.source,
        "split": args.split,
        "seed": args.seed,
        **metrics,
    }

    print(json.dumps(result, indent=2))
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"{args.source}_{args.split}_n{args.n or 'all'}.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
    logger.info("Wrote %s", out.relative_to(REPO))


if __name__ == "__main__":
    main()

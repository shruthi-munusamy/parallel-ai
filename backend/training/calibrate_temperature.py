"""
Fit a softmax temperature (Guo et al. 2017) for the active stance checkpoint,
so reported confidence tracks accuracy. Does not change predictions.

The temperature is fit on one set and scored on a separate one: by default fit
on 1,000 FEVER + VitaminC validation examples and scored on VitaminC test, the
only labeled split the fine-tuned model never saw (see evaluate_stance.py).
ECE on the fit set is reported too, but it is in-sample.

Usage:
    python -m backend.training.calibrate_temperature [--device mps]

Refit whenever STANCE_CHECKPOINT changes.
"""

import argparse
import json
import logging

import numpy as np
import torch

from backend.models.stance_detector import StanceDetector
from backend.training.evaluate_stance import REPO, RESULTS_DIR, cached_logits

logger = logging.getLogger(__name__)


def _fit_temperature(logits: torch.Tensor, targets: torch.Tensor) -> float:
    """Minimize NLL(logits / T, targets) over a single scalar T, via LBFGS."""
    log_t = torch.zeros(1, requires_grad=True)  # optimize in log-space: T = exp(log_t) > 0 always
    optimizer = torch.optim.LBFGS([log_t], lr=0.05, max_iter=100)
    nll = torch.nn.CrossEntropyLoss()

    def closure():
        optimizer.zero_grad()
        loss = nll(logits / log_t.exp(), targets)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(log_t.exp().item())


def _expected_calibration_error(probs: np.ndarray, targets: np.ndarray, n_bins: int = 15) -> float:
    """Mean gap between confidence and accuracy within confidence bins -- lower is better."""
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    correct = (predictions == targets).astype(float)

    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (confidences > lo) & (confidences <= hi)
        if not mask.any():
            continue
        bin_confidence = confidences[mask].mean()
        bin_accuracy = correct[mask].mean()
        ece += mask.mean() * abs(bin_confidence - bin_accuracy)
    return float(ece)


def _scores(logits: torch.Tensor, targets: torch.Tensor, temperature: float) -> dict:
    scaled = logits / temperature
    return {
        "ece": _expected_calibration_error(torch.softmax(scaled, dim=-1).numpy(), targets.numpy()),
        "nll": float(torch.nn.functional.cross_entropy(scaled, targets)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fit-source", default="combined", choices=["fever", "vitaminc", "combined"])
    parser.add_argument("--fit-split", default="validation", choices=["validation"])
    parser.add_argument("--fit-n", type=int, default=1000)
    parser.add_argument("--eval-source", default="vitaminc", choices=["fever", "vitaminc", "combined"])
    parser.add_argument("--eval-split", default="test", choices=["validation", "test"])
    parser.add_argument("--eval-n", type=int, default=None, help="default: the whole split")
    parser.add_argument("--device", default=None, help="e.g. mps or cuda")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for noisy in ("httpx", "httpcore", "filelock"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    if (args.fit_source, args.fit_split, args.fit_n) == (args.eval_source, args.eval_split, args.eval_n):
        parser.error("fit and eval sets are identical; the eval score would be in-sample")

    detector = StanceDetector()
    if args.device:
        detector.model.to(args.device)
        detector.device = args.device
    logger.info("Calibrating checkpoint=%r (finetuned=%s)", detector.checkpoint, detector.is_finetuned)

    fit_logits, fit_targets = cached_logits(detector, args.fit_source, args.fit_split, args.fit_n)
    eval_logits, eval_targets = cached_logits(detector, args.eval_source, args.eval_split, args.eval_n)

    temperature = _fit_temperature(fit_logits, fit_targets)
    result = {
        "checkpoint": detector.checkpoint,
        "temperature": temperature,
        "fit_set": {
            "source": args.fit_source, "split": args.fit_split, "n": int(len(fit_targets)),
            "before": _scores(fit_logits, fit_targets, 1.0),
            "after": _scores(fit_logits, fit_targets, temperature),
        },
        "eval_set": {
            "source": args.eval_source, "split": args.eval_split, "n": int(len(eval_targets)),
            "accuracy": float((eval_logits.argmax(-1) == eval_targets).float().mean()),
            "before": _scores(eval_logits, eval_targets, 1.0),
            "after": _scores(eval_logits, eval_targets, temperature),
        },
    }

    f, e = result["fit_set"], result["eval_set"]
    print(f"\nCheckpoint:   {detector.checkpoint}")
    print(f"Temperature:  {temperature:.4f}  (fit on {f['source']}/{f['split']}, n={f['n']})")
    print(f"Fit set ECE:  {f['before']['ece']:.4f} -> {f['after']['ece']:.4f}  (in-sample)")
    print(f"Eval set ECE: {e['before']['ece']:.4f} -> {e['after']['ece']:.4f}  "
          f"({e['source']}/{e['split']}, n={e['n']}, held out)")
    print(f"\nSet in .env: STANCE_TEMPERATURE={temperature:.4f}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"calibration_fit-{f['source']}-{f['split']}-n{args.fit_n or 'all'}_eval-{e['source']}-{e['split']}.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
    logger.info("Wrote %s", out.relative_to(REPO))


if __name__ == "__main__":
    main()

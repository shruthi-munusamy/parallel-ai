"""
Held-out evaluation metrics. Pure math on synthetic logits; the data-loading
path needs Hugging Face and is run manually via
`python -m backend.training.evaluate_stance`.
"""

import pytest
import torch

from backend.training.evaluate_stance import classification_metrics, wilson_interval

LABELS = {0: "REFUTES", 1: "NEUTRAL", 2: "SUPPORTS"}


class TestWilsonInterval:
    def test_contains_point_estimate_and_narrows_with_n(self):
        lo_small, hi_small = wilson_interval(87, 100)
        lo_big, hi_big = wilson_interval(8700, 10000)
        assert lo_small < 0.87 < hi_small
        assert lo_big < 0.87 < hi_big
        assert (hi_big - lo_big) < (hi_small - lo_small)

    def test_known_value(self):
        # 869/1000 -> about [0.847, 0.889]
        lo, hi = wilson_interval(869, 1000)
        assert lo == pytest.approx(0.8467, abs=1e-3)
        assert hi == pytest.approx(0.8885, abs=1e-3)

    def test_empty(self):
        assert wilson_interval(0, 0) == (0.0, 0.0)


class TestClassificationMetrics:
    def test_counts_and_confusion(self):
        logits = torch.tensor([
            [5.0, 0.0, 0.0],   # pred 0, true 0
            [0.0, 5.0, 0.0],   # pred 1, true 1
            [0.0, 0.0, 5.0],   # pred 2, true 2
            [0.0, 0.0, 5.0],   # pred 2, true 0
        ])
        targets = torch.tensor([0, 1, 2, 0])
        m = classification_metrics(logits, targets, LABELS)
        assert m["n"] == 4
        assert m["accuracy"] == 0.75
        assert m["confusion_matrix"]["rows_true_cols_pred"] == [[1, 0, 1], [0, 1, 0], [0, 0, 1]]
        assert m["f1_per_class"]["NEUTRAL"] == 1.0
        assert m["f1_per_class"]["REFUTES"] == pytest.approx(2 / 3)

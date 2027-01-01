"""Verify BenchmarkRunner fits FE + preprocessing strictly inside each CV fold."""
import os
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

from app.services.benchmarker import BenchmarkConfig, BenchmarkRunner
from app.services.fold_safe import FoldSafeFeaturePreprocessor


def test_benchmarker_refits_preprocessor_inside_every_cv_fold(tmp_path):
    rng = np.random.RandomState(42)
    n = 90
    x1 = rng.randn(n)
    x2 = rng.uniform(0, 10, size=n)
    y = ((x1 + 0.25 * x2 + rng.randn(n) * 0.4) > 1.2).astype(int)
    csv_path = tmp_path / "bench_fs.csv"
    pd.DataFrame({
        "CustomerID": np.arange(1, n + 1),
        "x1": x1,
        "x2": x2,
        "cat": rng.choice(["A", "B"], size=n),
        "target": y,
    }).to_csv(csv_path, index=False)

    fit_row_counts = []
    fit_feature_lists = []
    orig_record_fit = FoldSafeFeaturePreprocessor._record_fit

    def spy_record_fit(self, frame):
        fit_row_counts.append(len(frame))
        fit_feature_lists.append(list(self.feature_names_out_))
        return orig_record_fit(self, frame)

    cfg = BenchmarkConfig(
        dataset_name="bench_fs",
        dataset_path=str(csv_path),
        target_column="target",
        problem_type="classification",
        primary_metric="f1_weighted",
        condition="deterministic",
        enable_ensemble=False,
        models_to_train=["logistic_regression"],
        seed=42,
        n_folds=3,
        n_trials=1,
    )

    with patch.object(FoldSafeFeaturePreprocessor, "_record_fit", spy_record_fit):
        rec = BenchmarkRunner().run_benchmark(cfg)

    # Train split is 80% of 90 = 72 rows; each 3-fold CV training fold is 48 rows (< 72)
    assert any(c == 48 for c in fit_row_counts), f"Expected per-fold fits of 48 rows, got {fit_row_counts}"
    assert all(
        all("customerid" not in col.lower() for col in cols)
        for cols in fit_feature_lists
    ), f"CustomerID leaked into benchmark fold: {fit_feature_lists}"
    assert rec.holdout_used_for_selection is False
    assert rec.overall_cv_score is not None
    assert rec.overall_holdout_score is not None

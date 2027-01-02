"""Built-in sample datasets powered by scikit-learn (no internet download)."""
from __future__ import annotations

import pandas as pd
from sklearn.datasets import (
    load_breast_cancer,
    load_diabetes,
    load_iris,
    load_wine,
)

SAMPLE_DATASETS: dict[str, dict] = {
    "iris": {
        "key": "iris",
        "filename": "sample_iris.csv",
        "title": "Iris Flowers",
        "badge": "Sample data",
        "description": "Classic flower measurement table comparing three iris species by petal and sepal size.",
        "predicts": "Flower species (setosa, versicolor, or virginica)",
        "target_column": "species",
        "problem_type": "classification",
        "rows": 150,
        "columns": 5,
        "source": "scikit-learn built-in dataset (load_iris)",
        "warning": None,
        "loader": load_iris,
    },
    "wine": {
        "key": "wine",
        "filename": "sample_wine.csv",
        "title": "Wine Varieties",
        "badge": "Sample data",
        "description": "Chemical measurements of wines grown from three different grape cultivars.",
        "predicts": "Wine variety (class_0, class_1, or class_2)",
        "target_column": "wine_class",
        "problem_type": "classification",
        "rows": 178,
        "columns": 14,
        "source": "scikit-learn built-in dataset (load_wine)",
        "warning": None,
        "loader": load_wine,
    },
    "breast_cancer": {
        "key": "breast_cancer",
        "filename": "sample_breast_cancer.csv",
        "title": "Breast Cancer Wisconsin",
        "badge": "Sample data",
        "description": "Cell nucleus measurements from breast mass images labeled as malignant or benign.",
        "predicts": "Diagnosis label (malignant or benign)",
        "target_column": "diagnosis",
        "problem_type": "classification",
        "rows": 569,
        "columns": 31,
        "source": "scikit-learn built-in dataset (load_breast_cancer)",
        "warning": "For learning only — not medical advice.",
        "loader": load_breast_cancer,
    },
    "diabetes": {
        "key": "diabetes",
        "filename": "sample_diabetes.csv",
        "title": "Diabetes Progression",
        "badge": "Sample data",
        "description": "Ten standardized baseline health features paired with a one-year numeric progression score.",
        "predicts": "Disease progression (number)",
        "target_column": "disease_progression",
        "problem_type": "regression",
        "rows": 442,
        "columns": 11,
        "source": "scikit-learn built-in dataset (load_diabetes)",
        "warning": "For learning only — not medical advice.",
        "loader": load_diabetes,
    },
}


def list_sample_catalog() -> list[dict]:
    """Return public metadata for every built-in sample dataset."""
    out = []
    for meta in SAMPLE_DATASETS.values():
        out.append({
            "key": meta["key"],
            "title": meta["title"],
            "badge": meta["badge"],
            "description": meta["description"],
            "predicts": meta["predicts"],
            "target_column": meta["target_column"],
            "problem_type": meta["problem_type"],
            "rows": meta["rows"],
            "columns": meta["columns"],
            "source": meta["source"],
            "warning": meta["warning"],
        })
    return out


def build_sample_dataframe(sample_key: str) -> tuple[dict, pd.DataFrame]:
    """Load a built-in scikit-learn dataset with readable class names."""
    meta = SAMPLE_DATASETS.get(sample_key)
    if not meta:
        raise KeyError(sample_key)

    bunch = meta["loader"](as_frame=True)
    df = bunch.frame.copy()
    target_col = meta["target_column"]

    # Rename default 'target' column to a clear, plain-English name
    if "target" in df.columns and target_col != "target":
        df = df.rename(columns={"target": target_col})

    # Map numeric codes to readable class names for classification samples
    if meta["problem_type"] == "classification" and getattr(bunch, "target_names", None) is not None:
        names = [str(n) for n in bunch.target_names]
        df[target_col] = df[target_col].map(lambda v: names[int(v)] if 0 <= int(v) < len(names) else str(v))

    return meta, df

"""Regression test for GeminiProvider._build_analysis_prompt model catalog lookup."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

from app.llm.gemini import GeminiProvider
from app.services.model_registry import get_model_catalog


def test_gemini_build_analysis_prompt_uses_list_model_catalog():
    provider = GeminiProvider(api_key="")
    prompt = provider._build_analysis_prompt({
        "filename": "classification.csv",
        "rows": 300,
        "columns": ["Age", "Tenure", "Churn"],
        "target_column": "Churn",
        "problem_type": "classification",
        "column_profiles": [
            {"name": "Age", "inferred_type": "numerical"},
            {"name": "Tenure", "inferred_type": "numerical"},
            {"name": "Churn", "inferred_type": "categorical"},
        ],
    })
    assert "Available Classification Models:" in prompt
    assert "Available Regression Models:" in prompt
    for entry in get_model_catalog("classification"):
        assert entry["name"] in prompt
    for entry in get_model_catalog("regression"):
        assert entry["name"] in prompt

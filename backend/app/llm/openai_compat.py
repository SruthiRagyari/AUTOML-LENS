"""OpenAI-compatible LLM provider using httpx."""
import json
import logging
from typing import Optional
import httpx
from app.llm.base import LLMProvider, DatasetAnalysisResult
from app.services.model_registry import get_model_catalog
from app.services.pipeline_planner import AutoMLPipelinePlan, PipelinePlanValidator

logger = logging.getLogger(__name__)


class OpenAICompatProvider(LLMProvider):
    """LLM provider for OpenAI-compatible APIs (OpenAI, Azure, local)."""

    def __init__(self, api_key: str, base_url: str = "https://api.openai.com/v1",
                 model: str = "gpt-4o-mini"):
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self._available: Optional[bool] = None

    def get_provider_name(self) -> str:
        return "OpenAI Compatible"

    def is_available(self) -> bool:
        if self._available is not None:
            return self._available
        if not self.api_key:
            self._available = False
            return False
        try:
            with httpx.Client(timeout=10) as client:
                resp = client.get(
                    f"{self.base_url}/models",
                    headers={"Authorization": f"Bearer {self.api_key}"}
                )
                self._available = resp.status_code == 200
        except Exception:
            self._available = False
        return self._available

    async def _call(self, messages: list[dict], temperature: float = 0.1) -> str:
        async with httpx.AsyncClient(timeout=60) as client:
            resp = await client.post(
                f"{self.base_url}/chat/completions",
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": self.model,
                    "messages": messages,
                    "temperature": temperature,
                },
            )
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"]

    def _parse_json(self, text: str) -> dict:
        text = text.strip()
        if text.startswith("```json"):
            text = text[7:]
        elif text.startswith("```"):
            text = text[3:]
        if text.endswith("```"):
            text = text[:-3]
        return json.loads(text.strip())

    async def analyze_dataset(self, dataset_context: dict) -> DatasetAnalysisResult:
        system = (
            "You are an expert data scientist. Analyze the dataset and return ONLY "
            "a valid JSON object matching the specified schema. No markdown fences."
        )
        description_text = dataset_context.get("description_text") or json.dumps(
            dataset_context, default=str
        )
        catalog = json.dumps(
            dataset_context.get("feature_operation_catalog") or {}, default=str
        )
        clf_models = ", ".join(
            m["name"] for m in get_model_catalog("classification"))
        reg_models = ", ".join(
            m["name"] for m in get_model_catalog("regression"))
        user = (
            f"Dataset:\n{description_text}\n\n"
            "Return JSON with keys: problem_type, target_column, reasoning, "
            "problem_understanding, "
            "preprocessing (list of {{column, action, reason}}), "
            "feature_engineering (list of {{name, description, type}}), "
            "suggested_operations (list of {{column, operation, params, reason}}), "
            "useful_feature_candidates, potentially_irrelevant_columns, "
            "leakage_warnings, modelling_considerations, "
            "candidate_models (list of registry model names), "
            "model_recommendations (list of {{model_id, reason, suitability, strengths, limitations}}), recommended_metric, "
            "optimization_strategy, warnings (list), confidence (0-1).\n\n"
            "Feature-engineering rules: suggested_operations may ONLY use operation "
            f"names allowed per column in this catalog {catalog}; never propose an "
            "operation for the target column; do not write code - the registry "
            "validates every entry and rejects anything unknown. "
            "\n\nModel-selection rules: model_recommendations may ONLY use "
            "registry model names for this problem type - "
            f"classification: {clf_models}; regression: {reg_models} - "
            "recommending 2-6 models. Never invent names and never write "
            "code; unknown or incompatible model_ids are rejected with a reason."
        )
        for attempt in range(2):
            try:
                text = await self._call([
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ])
                raw = self._parse_json(text)
                return self.validate_analysis(raw, dataset_context)
            except Exception as e:
                if attempt == 0:
                    logger.warning(f"OpenAI analysis attempt 1 failed: {e}")
                    user += "\nReturn ONLY pure JSON."
                else:
                    raise RuntimeError(f"OpenAI analysis failed: {e}")

    async def plan_pipeline(self, dataset_context: dict) -> AutoMLPipelinePlan:
        """Generate a structured, registry-validated AutoML pipeline plan using OpenAI-compatible API."""
        system = (
            "You are an expert AutoML architect. Design a structured AutoML pipeline plan. "
            "Return ONLY a valid JSON object matching the requested schema. No code, no markdown fences."
        )
        description_text = dataset_context.get("description_text") or json.dumps(dataset_context, default=str)
        catalog = json.dumps(dataset_context.get("feature_operation_catalog") or {}, default=str)
        clf_models = ", ".join(m["name"] for m in get_model_catalog("classification"))
        reg_models = ", ".join(m["name"] for m in get_model_catalog("regression"))
        target_col = dataset_context.get("target_column", "target")

        user = (
            f"Dataset Context:\n{description_text}\n\n"
            "Return JSON matching this exact schema:\n"
            "{\n"
            f'  "problem_type": "classification" or "regression",\n'
            f'  "target_column": "{target_col}",\n'
            f'  "primary_metric": "f1_weighted" or "neg_root_mean_squared_error",\n'
            '  "preprocessing_strategy": {"numeric_imputation": "median", "categorical_imputation": "most_frequent", "scaling": "standard", "max_categories": 20},\n'
            '  "feature_operations": [{"column": "col_name", "operation": "op_name", "params": {}, "reason": "why"}],\n'
            '  "candidate_models": ["model_1", "model_2"],\n'
            '  "hyperparameter_strategy": {"n_trials": 20, "n_folds": 5, "mode": "automl"},\n'
            '  "ensemble_strategy": {"enabled": true, "strategies": ["weighted_average", "soft_voting", "stacking"]},\n'
            '  "rationale": "Why this configuration fits the dataset."\n'
            "}\n\n"
            f"Constraints:\n"
            f"- candidate_models MUST be from: classification: {clf_models} | regression: {reg_models}\n"
            f"- feature_operations MUST be from catalog: {catalog}. NEVER target '{target_col}'.\n"
            "- No arbitrary Python code. Return ONLY valid JSON."
        )

        for attempt in range(2):
            try:
                text = await self._call([
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ])
                raw = self._parse_json(text)
                return PipelinePlanValidator.validate_and_sanitize(
                    raw, dataset_context, provider_used=self.get_provider_name(), model_used=self.model
                )
            except Exception as e:
                if attempt == 0:
                    logger.warning(f"OpenAI pipeline planning attempt 1 failed: {e}")
                    user += "\nReturn ONLY pure JSON."
                else:
                    raise RuntimeError(f"OpenAI pipeline planning failed: {e}")

    async def explain_results(self, results_context: dict) -> str:
        messages = [
            {"role": "system", "content": "You are an ML expert. Explain real experiment results. Do not invent numbers."},
            {"role": "user", "content": f"Results:\n{json.dumps(results_context, default=str)}"},
        ]
        return await self._call(messages, temperature=0.3)

    async def chat(self, message: str, experiment_context: Optional[dict] = None,
                   history: Optional[list] = None, context_mode: str = "general", **kwargs) -> str:
        system = (
            "You are AutoML-Lens AI, an intelligent, helpful, and versatile general-purpose AI assistant. "
            "You can answer general knowledge questions, write and debug code, explain concepts across science, "
            "engineering, mathematics, philosophy, literature, and everyday life, as well as assist with machine learning and data science. "
            "When specific AutoML-Lens project/experiment context is provided, use it accurately to explain the user's models, "
            "datasets, metrics, and results. When no project context is provided, answer helpfully as a general-purpose AI. "
            "Format your responses cleanly in Markdown with bold headers, bullet lists, and syntax-highlighted code blocks."
        )
        if context_mode == "project" and experiment_context:
            system += f"\n\n[Active AutoML-Lens Project Context]:\n{json.dumps(experiment_context, indent=2, default=str)}"

        messages = self._build_chat_messages(message, experiment_context, history, context_mode)
        return await self._call(messages, temperature=0.7)

    def _build_chat_messages(self, message: str, experiment_context: Optional[dict],
                             history: Optional[list], context_mode: str) -> list[dict]:
        system = (
            "You are a helpful, accurate, general-purpose AI assistant built into AutoML-Lens. "
            "Answer questions on any normal topic - programming, science, math, writing, learning, "
            "everyday life, data science, and machine learning. "
            "When AutoML-Lens experiment context is provided, reference only the real numbers and "
            "fields from that context and never invent metrics. "
            "Format responses cleanly in Markdown using fenced code blocks with language tags for code."
        )
        if context_mode == "project" and experiment_context:
            system += f"\n\n[Active AutoML-Lens Experiment Context]:\n{json.dumps(experiment_context, indent=2, default=str)}"

        messages = [{"role": "system", "content": system}]
        cleaned_history = []
        if history:
            for item in history[-30:]:
                if not isinstance(item, dict):
                    continue
                content = str(item.get("content", "")).strip()
                if not content:
                    continue
                role = "user" if str(item.get("role", "user")).strip().lower() == "user" else "assistant"
                cleaned_history.append({"role": role, "content": content})

        if cleaned_history and cleaned_history[-1]["role"] == "user" and cleaned_history[-1]["content"] == message.strip():
            cleaned_history.pop()

        messages.extend(cleaned_history)
        messages.append({"role": "user", "content": message})
        return messages

    async def chat_stream(self, message: str, experiment_context: Optional[dict] = None,
                          history: Optional[list] = None, context_mode: str = "general", **kwargs):
        messages = self._build_chat_messages(message, experiment_context, history, context_mode)
        async with httpx.AsyncClient(timeout=120) as client:
            async with client.stream(
                "POST",
                f"{self.base_url}/chat/completions",
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": self.model,
                    "messages": messages,
                    "temperature": 0.7,
                    "stream": True,
                },
            ) as resp:
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    if not line or not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    try:
                        payload = json.loads(data)
                        delta = payload["choices"][0].get("delta", {}).get("content", "")
                        if delta:
                            yield delta
                    except (ValueError, KeyError, IndexError):
                        continue

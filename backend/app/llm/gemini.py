"""Google Gemini LLM provider using the official google-genai SDK."""
import asyncio
import json
import logging
import re
from typing import Any, AsyncIterator, Optional

from app.llm.base import LLMProvider, DatasetAnalysisResult
from app.services.model_registry import get_model_catalog
from app.services.pipeline_planner import AutoMLPipelinePlan, PipelinePlanValidator
from app.services.weather import fetch_weather_for_query

logger = logging.getLogger(__name__)

GENERAL_SYSTEM_INSTRUCTION = (
    "You are a helpful, friendly, general-purpose AI assistant. "
    "Answer questions on any normal topic - everyday life, weather, news, science, math, "
    "writing, learning, coding, data science, and machine learning. "
    "For questions about current events or office holders, give your best helpful answer from your training knowledge "
    "without repeating disclaimers — the app adds a single outdated-answer notice automatically when needed. "
    "Do not repeat any disclaimer about lacking live web search. "
    "Do NOT mention AutoML-Lens, datasets, or the user's experiments unless experiment context "
    "is explicitly provided below or the user asks about them. "
    "When experiment context IS provided, use only the real numbers and fields from that context "
    "and never invent metrics. "
    "Format responses cleanly in Markdown. Use inline backticks for short names or expressions, "
    "and fenced code blocks with language tags only for multi-line code examples."
)

LIVE_SEARCH_PATTERN = re.compile(
    r"\b("
    r"weather|forecast|temperature|humidity|rain|monsoon|cyclone|storm|"
    r"news|headline|headlines|breaking|"
    r"today|tonight|yesterday|tomorrow|right now|currently|current|"
    r"latest|recent|live|update|updates|"
    r"stock price|share price|sensex|nifty|bitcoin|crypto|exchange rate|"
    r"score|match|who won|election|result|results|"
    r"price of|gold rate|petrol price|diesel price|release date|"
    r"president|prime minister|chief minister|ceo|governor|mayor|who is the current"
    r")\b",
    re.IGNORECASE,
)

SEARCH_UNAVAILABLE_NOTE = (
    "> Note: Live web search is not available right now, so details about recent events "
    "or current office holders may be outdated.\n\n"
)


def _is_transient_server_error(exc: Exception) -> bool:
    msg = f"{type(exc).__name__} {exc}".upper()
    return any(tok in msg for tok in ("503", "UNAVAILABLE", "DEADLINE_EXCEEDED", "500", "INTERNAL"))


def _needs_web_search(message: str) -> bool:
    return bool(LIVE_SEARCH_PATTERN.search(message or ""))


def _is_grounding_quota_or_tool_error(exc: Exception) -> bool:
    msg = f"{type(exc).__name__} {exc}".upper()
    return any(
        token in msg
        for token in (
            "RESOURCE_EXHAUSTED",
            "429",
            "FAILED_PRECONDITION",
            "GROUNDING",
            "GOOGLE_SEARCH",
            "TOOL",
            "BILLING",
            "QUOTA",
            "PERMISSION_DENIED",
        )
    )


def _extract_grounding_sources(obj: Any) -> list[dict[str, str]]:
    """Extract deduplicated web source links from Gemini grounding_metadata."""
    sources: list[dict[str, str]] = []
    seen: set[str] = set()
    candidates = getattr(obj, "candidates", None) or []
    for cand in candidates:
        gm = getattr(cand, "grounding_metadata", None)
        if not gm:
            continue
        chunks = getattr(gm, "grounding_chunks", None) or []
        for ch in chunks:
            web = getattr(ch, "web", None)
            if not web:
                continue
            uri = (getattr(web, "uri", None) or "").strip()
            if not uri or uri in seen:
                continue
            title = (getattr(web, "title", None) or uri).strip()
            seen.add(uri)
            sources.append({"title": title, "url": uri})
    return sources


def _format_sources_markdown(sources: list[dict[str, str]]) -> str:
    if not sources:
        return ""
    lines = ["", "", "**Sources**"]
    for src in sources[:6]:
        title = src["title"].replace("[", "(").replace("]", ")")
        lines.append(f"- [{title}]({src['url']})")
    return "\n".join(lines)


def _dedupe_and_normalize_history(
    history: Optional[list], current_message: str
) -> list[dict[str, str]]:
    """Prepare clean alternating user/model turns without duplicating the current message."""
    if not history:
        return []

    raw_items: list[dict[str, str]] = []
    for item in history[-30:]:
        if not isinstance(item, dict):
            continue
        content = str(item.get("content", "")).strip()
        if not content:
            continue
        role_raw = str(item.get("role", "user")).strip().lower()
        role = "user" if role_raw == "user" else "model"
        raw_items.append({"role": role, "content": content})

    # Drop trailing user message if it duplicates the message being sent now.
    current_stripped = current_message.strip()
    if raw_items and raw_items[-1]["role"] == "user" and raw_items[-1]["content"] == current_stripped:
        raw_items.pop()

    # Gemini multi-turn history should start with a user turn and alternate cleanly.
    while raw_items and raw_items[0]["role"] != "user":
        raw_items.pop(0)

    merged: list[dict[str, str]] = []
    for item in raw_items:
        if merged and merged[-1]["role"] == item["role"]:
            merged[-1]["content"] += "\n\n" + item["content"]
        else:
            merged.append(item)

    # Ensure history ends on a model turn before sending the next user message.
    if merged and merged[-1]["role"] == "user":
        merged.pop()

    return merged


def _build_system_instruction(
    experiment_context: Optional[dict], context_mode: str
) -> str:
    if context_mode == "project" and experiment_context:
        return (
            GENERAL_SYSTEM_INSTRUCTION
            + "\n\n[Active AutoML-Lens Experiment Context]:\n"
            + json.dumps(experiment_context, indent=2, default=str)
        )
    return GENERAL_SYSTEM_INSTRUCTION


class GeminiProvider(LLMProvider):
    """LLM provider using the official Google GenAI SDK (google-genai)."""

    def __init__(
        self,
        api_key: str,
        model_name: str = "gemini-3.5-flash-lite",
        enable_search_grounding: bool = True,
    ):
        self.api_key = api_key
        self.model_name = model_name
        self.enable_search_grounding = enable_search_grounding
        self._available: Optional[bool] = None
        self.client = None
        self._types = None
        try:
            from google import genai
            from google.genai import types

            self._types = types
            if self.api_key:
                self.client = genai.Client(api_key=self.api_key)
        except ImportError:
            logger.warning("google-genai package is not installed.")

    def get_provider_name(self) -> str:
        return "Google Gemini"

    def is_available(self) -> bool:
        if self._available is not None:
            return self._available
        if not self.api_key or not self.client:
            self._available = False
            return False
        try:
            config = None
            if self._types is not None:
                config = self._types.GenerateContentConfig(max_output_tokens=1)
            self.client.models.generate_content(
                model=self.model_name,
                contents="ping",
                config=config,
            )
            self._available = True
        except Exception as e:
            logger.warning("Gemini availability check failed: %s (%s)", type(e).__name__, e)
            self._available = False
        return self._available

    def _parse_json_response(self, text: str) -> dict:
        """Extract JSON from potentially markdown-wrapped response."""
        text = (text or "").strip()
        if text.startswith("```"):
            lines = text.split("\n")
            lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            text = "\n".join(lines).strip()
        start = text.find("{")
        end = text.rfind("}") + 1
        if start >= 0 and end > start:
            text = text[start:end]
        return json.loads(text)

    def _build_analysis_prompt(self, ctx: dict) -> str:
        """Build structured prompt for LLM dataset analysis."""
        clf_models = [m["name"] for m in get_model_catalog("classification")]
        reg_models = [m["name"] for m in get_model_catalog("regression")]
        return f"""You are an expert AutoML system. Analyze this dataset profile and recommend an ML pipeline.

Dataset Profile:
- Name: {ctx.get('filename', 'unknown')}
- Rows: {ctx.get('rows', 0)}, Columns: {ctx.get('columns', 0)}
- Target Column: {ctx.get('target_column', 'not specified')}
- Problem Type Hint: {ctx.get('problem_type', 'auto')}
- Task Description: {ctx.get('task_description', 'none')}
- Missing Values: {ctx.get('total_missing_percentage', 0)}%
- Duplicates: {ctx.get('duplicate_percentage', 0)}%
- Column Types: {json.dumps(ctx.get('column_type_summary', {}))}
- Data Warnings: {json.dumps(ctx.get('warnings', []))}

Columns (up to 30):
{json.dumps(ctx.get('column_profiles', [])[:30], indent=2, default=str)}

Available Classification Models: {json.dumps(clf_models)}
Available Regression Models: {json.dumps(reg_models)}

IMPORTANT: Return ONLY a valid JSON object with these exact keys:
{{
  "problem_type": "classification" or "regression",
  "target_column": "exact column name",
  "reasoning": "clear explanation",
  "problem_understanding": "brief summary",
  "preprocessing": [{{"step": "name", "description": "why"}}],
  "feature_engineering": [{{"name": "feature", "description": "why", "type": "derived"}}],
  "suggested_operations": [],
  "candidate_models": ["model_name_1", "model_name_2", "model_name_3"],
  "model_recommendations": [],
  "recommended_metric": "f1_weighted" or "accuracy" or "roc_auc" or "r2" or "neg_root_mean_squared_error",
  "optimization_strategy": "Optuna TPE with CV",
  "warnings": [],
  "useful_feature_candidates": [],
  "potentially_irrelevant_columns": [],
  "leakage_warnings": [],
  "modelling_considerations": []
}}"""

    def _build_pipeline_plan_prompt(self, ctx: dict) -> str:
        """Build structured prompt for registry-validated AutoML pipeline planning."""
        return f"""You are an expert AutoML pipeline architect. Produce a structured JSON AutoMLPipelinePlan.

Dataset:
{json.dumps(ctx, indent=2, default=str)}

Return ONLY valid JSON."""

    async def _generate_text(self, prompt: str) -> str:
        response = await self.client.aio.models.generate_content(
            model=self.model_name,
            contents=prompt,
        )
        return response.text or ""

    async def plan_pipeline(self, dataset_context: dict) -> AutoMLPipelinePlan:
        """Generate a structured, registry-validated AutoML pipeline plan using Gemini."""
        if not self.client:
            raise RuntimeError("Gemini client not initialized")

        prompt = self._build_pipeline_plan_prompt(dataset_context)
        for attempt in range(2):
            try:
                text = await self._generate_text(prompt)
                raw = self._parse_json_response(text)
                return PipelinePlanValidator.validate_and_sanitize(
                    raw, dataset_context, provider_used=self.get_provider_name(), model_used=self.model_name
                )
            except Exception as e:
                if attempt == 0:
                    logger.warning("Gemini pipeline planning attempt 1 failed: %s, retrying...", e)
                    prompt += "\n\nIMPORTANT: Return ONLY pure JSON. No markdown fences. No code."
                else:
                    raise RuntimeError(f"Gemini pipeline planning failed after 2 attempts: {e}")

    async def analyze_dataset(self, dataset_context: dict) -> DatasetAnalysisResult:
        if not self.client:
            raise RuntimeError("Gemini client not initialized")

        prompt = self._build_analysis_prompt(dataset_context)
        for attempt in range(2):
            try:
                text = await self._generate_text(prompt)
                raw = self._parse_json_response(text)
                return self.validate_analysis(raw, dataset_context)
            except Exception as e:
                if attempt == 0:
                    logger.warning("Gemini analysis attempt 1 failed: %s, retrying...", e)
                    prompt += "\n\nIMPORTANT: Return ONLY pure JSON. No markdown. No explanation."
                else:
                    raise RuntimeError(f"Gemini dataset analysis failed after 2 attempts: {e}")

    async def explain_results(self, results_context: dict) -> str:
        if not self.client:
            raise RuntimeError("Gemini client not initialized")

        prompt = f"""You are an ML expert explaining real experiment results.
IMPORTANT: Do NOT invent any numbers. Only reference the data provided below.

Experiment Results:
{json.dumps(results_context, indent=2, default=str)}

Provide a clear, professional explanation covering:
1. Which model won and its score
2. How it compared to other models
3. Key hyperparameters that contributed to performance
4. Any observations or recommendations
Keep it concise (3-5 paragraphs)."""

        return await self._generate_text(prompt)

    def _build_chat_session_args(
        self,
        message: str,
        experiment_context: Optional[dict],
        history: Optional[list],
        context_mode: str,
        use_search: bool = False,
        extra_instruction: str = "",
    ) -> dict[str, Any]:
        types = self._types
        turns = _dedupe_and_normalize_history(history, message)
        gemini_history = [
            types.Content(
                role=turn["role"],
                parts=[types.Part.from_text(text=turn["content"])],
            )
            for turn in turns
        ]
        sys_inst = _build_system_instruction(experiment_context, context_mode)
        if extra_instruction:
            sys_inst += "\n\n" + extra_instruction
        config_kwargs: dict[str, Any] = {
            "system_instruction": sys_inst,
            "temperature": 0.7,
        }
        if use_search:
            config_kwargs["tools"] = [types.Tool(google_search=types.GoogleSearch())]
        config = types.GenerateContentConfig(**config_kwargs)
        return {
            "model": self.model_name,
            "history": gemini_history or None,
            "config": config,
        }

    def _should_use_search(self, message: str, context_mode: str) -> bool:
        return bool(
            self.enable_search_grounding
            and context_mode != "project"
            and _needs_web_search(message)
        )

    async def chat(self, message: str, experiment_context: Optional[dict] = None,
                   history: Optional[list] = None, context_mode: str = "general", **kwargs) -> str:
        if not self.client or not self._types:
            raise RuntimeError("Gemini client not initialized")

        if context_mode != "project":
            weather_reply = await fetch_weather_for_query(message)
            if weather_reply:
                return weather_reply

        use_search = self._should_use_search(message, context_mode)
        if use_search:
            try:
                args = self._build_chat_session_args(
                    message, experiment_context, history, context_mode, use_search=True
                )
                chat_session = self.client.aio.chats.create(**args)
                response = await chat_session.send_message(message)
                text = response.text or ""
                sources = _extract_grounding_sources(response)
                return text + _format_sources_markdown(sources)
            except Exception as exc:
                if not _is_grounding_quota_or_tool_error(exc):
                    raise
                logger.warning("Gemini Google Search grounding unavailable (%s); falling back without search.", type(exc).__name__)
                args = self._build_chat_session_args(
                    message,
                    experiment_context,
                    history,
                    context_mode,
                    use_search=False,
                    extra_instruction=(
                        "The app already added ONE notice that details may be outdated. "
                        "Do NOT add another warning or disclaimer about not having live search."
                    ),
                )
                chat_session = self.client.aio.chats.create(**args)
                response = await chat_session.send_message(message)
                return SEARCH_UNAVAILABLE_NOTE + (response.text or "")

        args = self._build_chat_session_args(message, experiment_context, history, context_mode, use_search=False)
        chat_session = self.client.aio.chats.create(**args)
        response = await chat_session.send_message(message)
        return response.text or ""

    async def chat_stream(self, message: str, experiment_context: Optional[dict] = None,
                          history: Optional[list] = None, context_mode: str = "general",
                          **kwargs) -> AsyncIterator[str]:
        if not self.client or not self._types:
            raise RuntimeError("Gemini client not initialized")

        if context_mode != "project":
            weather_reply = await fetch_weather_for_query(message)
            if weather_reply:
                yield weather_reply
                return

        use_search = self._should_use_search(message, context_mode)
        if use_search:
            emitted_any = False
            sources: list[dict[str, str]] = []
            seen_urls: set[str] = set()
            try:
                args = self._build_chat_session_args(
                    message, experiment_context, history, context_mode, use_search=True
                )
                chat_session = self.client.aio.chats.create(**args)
                stream = await chat_session.send_message_stream(message)
                async for chunk in stream:
                    for src in _extract_grounding_sources(chunk):
                        if src["url"] not in seen_urls:
                            seen_urls.add(src["url"])
                            sources.append(src)
                    if chunk.text:
                        emitted_any = True
                        yield chunk.text
                if sources:
                    yield _format_sources_markdown(sources)
                return
            except Exception as exc:
                if emitted_any or not _is_grounding_quota_or_tool_error(exc):
                    raise
                logger.warning("Gemini Google Search grounding unavailable (%s); falling back without search.", type(exc).__name__)
                yield SEARCH_UNAVAILABLE_NOTE
                args = self._build_chat_session_args(
                    message,
                    experiment_context,
                    history,
                    context_mode,
                    use_search=False,
                    extra_instruction=(
                        "The app already added ONE notice that details may be outdated. "
                        "Do NOT add another warning or disclaimer about not having live search."
                    ),
                )
                chat_session = self.client.aio.chats.create(**args)
                stream = await chat_session.send_message_stream(message)
                async for chunk in stream:
                    if chunk.text:
                        yield chunk.text
                return

        for attempt in range(2):
            emitted = False
            try:
                args = self._build_chat_session_args(message, experiment_context, history, context_mode, use_search=False)
                chat_session = self.client.aio.chats.create(**args)
                stream = await chat_session.send_message_stream(message)
                async for chunk in stream:
                    if chunk.text:
                        emitted = True
                        yield chunk.text
                return
            except Exception as exc:
                if attempt == 0 and not emitted and _is_transient_server_error(exc):
                    logger.warning("Gemini temporary %s; retrying once...", type(exc).__name__)
                    await asyncio.sleep(1.0)
                    continue
                raise

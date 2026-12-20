"""Unified async LLM client enforcing strict Pydantic structured outputs."""

from __future__ import annotations

import asyncio
import json
import logging
import random
import re
from typing import Any, TypeVar

from anthropic import AsyncAnthropic
from anthropic.types import MessageParam, ToolChoiceToolParam, ToolParam
from google import genai
from google.genai import types as genai_types
from openai import AsyncOpenAI
from pydantic import BaseModel, ValidationError

from lead_enricher.config import Settings
from lead_enricher.llm.pricing import CostTracker
from lead_enricher.processing.cleaner import estimate_tokens

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)

PROVIDER_BASE_URLS: dict[str, str] = {
    "groq": "https://api.groq.com/openai/v1",
    "together": "https://api.together.xyz/v1",
}


def _extract_json_object(raw_text: str) -> str:
    """Recover a JSON object string if the model wrapped it in markdown fences."""
    stripped = raw_text.strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        return stripped
    fenced = JSON_FENCE_RE.search(stripped)
    if fenced:
        return fenced.group(1)
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start != -1 and end > start:
        return stripped[start : end + 1]
    return stripped


class StructuredLLMClient:
    """Multi-provider LLM wrapper with schema enforcement, retries, and token accounting."""

    def __init__(self, settings: Settings, max_retries: int = 3) -> None:
        self._settings = settings
        self._provider = settings.llm_provider
        self._model = settings.resolved_model()
        self._api_key = settings.resolved_api_key()
        self._max_retries = max_retries

        if not self._api_key:
            raise ValueError(
                f"Missing API key for provider '{self._provider}'. "
                f"Set the corresponding environment variable in .env."
            )

        self._genai_client: genai.Client | None = None
        self._openai_client: AsyncOpenAI | None = None
        self._anthropic_client: AsyncAnthropic | None = None

        if self._provider == "gemini":
            self._genai_client = genai.Client(api_key=self._api_key)
        elif self._provider == "anthropic":
            self._anthropic_client = AsyncAnthropic(api_key=self._api_key)
        else:
            base_url: str | None = None
            if self._provider == "ollama":
                base_url = settings.ollama_base_url
            elif self._provider in PROVIDER_BASE_URLS:
                base_url = PROVIDER_BASE_URLS[self._provider]
            self._openai_client = AsyncOpenAI(api_key=self._api_key, base_url=base_url)

    @property
    def provider(self) -> str:
        return self._provider

    @property
    def model(self) -> str:
        return self._model

    async def close(self) -> None:
        """Close underlying async HTTP clients cleanly."""
        if self._openai_client is not None:
            await self._openai_client.close()
        if self._anthropic_client is not None:
            await self._anthropic_client.close()

    async def _call_gemini(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
    ) -> tuple[T, int, int]:
        assert self._genai_client is not None
        config = genai_types.GenerateContentConfig(
            system_instruction=system_prompt,
            response_mime_type="application/json",
            response_schema=response_model,
            temperature=0.0,
        )

        def _invoke() -> Any:
            assert self._genai_client is not None
            return self._genai_client.models.generate_content(
                model=self._model,
                contents=user_prompt,
                config=config,
            )

        resp = await asyncio.to_thread(_invoke)
        usage = getattr(resp, "usage_metadata", None)
        prompt_tokens = int(getattr(usage, "prompt_token_count", 0) or 0)
        completion_tokens = int(getattr(usage, "candidates_token_count", 0) or 0)
        raw_text = str(getattr(resp, "text", "") or "")
        if not prompt_tokens:
            prompt_tokens = estimate_tokens(system_prompt + user_prompt)
        if not completion_tokens:
            completion_tokens = estimate_tokens(raw_text)

        parsed = response_model.model_validate_json(_extract_json_object(raw_text))
        return parsed, prompt_tokens, completion_tokens

    async def _call_openai_compat(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
    ) -> tuple[T, int, int]:
        assert self._openai_client is not None
        messages: list[Any] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        if self._provider == "openai":
            parsed_resp = await self._openai_client.beta.chat.completions.parse(
                model=self._model,
                messages=messages,
                response_format=response_model,
                temperature=0.0,
            )
            message = parsed_resp.choices[0].message
            usage = parsed_resp.usage
            prompt_tokens = (
                int(usage.prompt_tokens) if usage else estimate_tokens(system_prompt + user_prompt)
            )
            completion_tokens = int(usage.completion_tokens) if usage else 0
            if message.parsed is not None:
                return message.parsed, prompt_tokens, completion_tokens
            raw = message.content or "{}"
            return (
                response_model.model_validate_json(_extract_json_object(raw)),
                prompt_tokens,
                completion_tokens,
            )

        schema_json = json.dumps(response_model.model_json_schema(), indent=2)
        enforced_system = (
            f"{system_prompt}\n\n"
            f"Respond ONLY with a valid JSON object strictly matching this JSON Schema:\n{schema_json}"
        )
        resp = await self._openai_client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": enforced_system},
                {"role": "user", "content": user_prompt},
            ],
            response_format={"type": "json_object"},
            temperature=0.0,
        )
        raw = resp.choices[0].message.content or "{}"
        usage = resp.usage
        prompt_tokens = (
            int(usage.prompt_tokens) if usage else estimate_tokens(enforced_system + user_prompt)
        )
        completion_tokens = int(usage.completion_tokens) if usage else estimate_tokens(raw)
        return (
            response_model.model_validate_json(_extract_json_object(raw)),
            prompt_tokens,
            completion_tokens,
        )

    async def _call_anthropic(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
    ) -> tuple[T, int, int]:
        assert self._anthropic_client is not None
        tool_name = f"emit_{response_model.__name__.lower()}"
        tool_def: ToolParam = {
            "name": tool_name,
            "description": f"Return structured {response_model.__name__} JSON.",
            "input_schema": response_model.model_json_schema(),
        }
        tool_choice: ToolChoiceToolParam = {"type": "tool", "name": tool_name}
        messages: list[MessageParam] = [{"role": "user", "content": user_prompt}]
        resp = await self._anthropic_client.messages.create(
            model=self._model,
            max_tokens=2048,
            system=system_prompt,
            messages=messages,
            tools=[tool_def],
            tool_choice=tool_choice,
        )
        prompt_tokens = int(resp.usage.input_tokens)
        completion_tokens = int(resp.usage.output_tokens)
        for block in resp.content:
            if getattr(block, "type", None) == "tool_use":
                tool_input = getattr(block, "input", {})
                return response_model.model_validate(tool_input), prompt_tokens, completion_tokens
        raise ValueError("Anthropic response did not contain a tool_use block.")

    async def complete_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
        cost_tracker: CostTracker,
    ) -> T:
        """Execute a structured LLM request with retries and token/cost accounting."""
        last_exc: Exception | None = None
        for attempt in range(self._max_retries + 1):
            try:
                if self._provider == "gemini":
                    result, in_tok, out_tok = await self._call_gemini(
                        system_prompt, user_prompt, response_model
                    )
                elif self._provider == "anthropic":
                    result, in_tok, out_tok = await self._call_anthropic(
                        system_prompt, user_prompt, response_model
                    )
                else:
                    result, in_tok, out_tok = await self._call_openai_compat(
                        system_prompt, user_prompt, response_model
                    )
                cost_tracker.record(in_tok, out_tok)
                return result
            except (ValidationError, json.JSONDecodeError) as exc:
                last_exc = exc
                logger.warning(
                    "Structured output validation failed (attempt %d): %s", attempt + 1, exc
                )
            except Exception as exc:
                last_exc = exc
                logger.warning(
                    "LLM request error on %s/%s (attempt %d/%d): %s",
                    self._provider,
                    self._model,
                    attempt + 1,
                    self._max_retries + 1,
                    exc,
                )

            if attempt < self._max_retries:
                backoff = min(12.0, (1.5 * (2**attempt)) + random.uniform(0.0, 0.5))
                await asyncio.sleep(backoff)

        assert last_exc is not None
        raise RuntimeError(
            f"Structured LLM call failed after {self._max_retries + 1} attempts: {last_exc}"
        ) from last_exc

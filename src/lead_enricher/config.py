"""Application configuration loaded from environment variables and .env."""

from __future__ import annotations

from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

LLMProvider = Literal["gemini", "openai", "anthropic", "groq", "together", "ollama"]
SearchProviderName = Literal["duckduckgo", "tavily", "serpapi", "none"]

DEFAULT_MODELS: dict[LLMProvider, str] = {
    "gemini": "gemini-3.5-flash-lite",
    "openai": "gpt-4o-mini",
    "anthropic": "claude-haiku-4-5",
    "groq": "llama-3.3-70b-versatile",
    "together": "meta-llama/Llama-3.3-70B-Instruct-Turbo",
    "ollama": "qwen2.5:7b",
}


class Settings(BaseSettings):
    """Runtime settings for crawling, context budgeting, search, and LLM calls."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    llm_provider: LLMProvider = "gemini"
    llm_model: str = ""

    gemini_api_key: str = ""
    openai_api_key: str = ""
    anthropic_api_key: str = ""
    groq_api_key: str = ""
    together_api_key: str = ""
    ollama_base_url: str = "http://localhost:11434/v1"

    search_provider: SearchProviderName = "duckduckgo"
    tavily_api_key: str = ""
    serpapi_api_key: str = ""

    max_subpages_per_domain: int = Field(default=4, ge=0, le=12)
    max_agent_steps: int = Field(default=6, ge=1, le=15)
    max_page_tokens: int = Field(default=3500, ge=500, le=16000)
    max_context_tokens: int = Field(default=12000, ge=2000, le=64000)
    page_timeout_ms: int = Field(default=20000, ge=3000, le=90000)
    max_concurrent_domains: int = Field(default=2, ge=1, le=8)
    headless: bool = True

    def resolved_model(self) -> str:
        """Return explicit model override or provider default."""
        return self.llm_model.strip() or DEFAULT_MODELS[self.llm_provider]

    def resolved_api_key(self) -> str:
        """Return the API key corresponding to the active LLM provider."""
        mapping: dict[LLMProvider, str] = {
            "gemini": self.gemini_api_key,
            "openai": self.openai_api_key,
            "anthropic": self.anthropic_api_key,
            "groq": self.groq_api_key,
            "together": self.together_api_key,
            "ollama": "ollama",
        }
        return mapping[self.llm_provider].strip()

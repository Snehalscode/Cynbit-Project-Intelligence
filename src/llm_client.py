"""LLM access layer.

Modes (env CYNBIT_LLM_MODE):
  auto (default) - live Claude API if ANTHROPIC_API_KEY is set and the `anthropic`
                   package is installed, otherwise the offline mock engine
  live           - always the Anthropic API (errors surface as LLMError)
  mock           - always the offline heuristic engine (no network, deterministic)

Env: ANTHROPIC_API_KEY, CYNBIT_LLM_MODEL (default below), CYNBIT_LLM_MAX_TOKENS.
"""
from __future__ import annotations

import os
from typing import Optional

from src.mock_llm import MockLLM

DEFAULT_MODEL = "claude-sonnet-5-5"


class LLMError(RuntimeError):
    """The live LLM call failed (network, auth, quota, ...)."""


class LLMClient:
    def __init__(self, mode: Optional[str] = None, model: Optional[str] = None,
                 api_key: Optional[str] = None):
        requested = (mode or os.getenv("CYNBIT_LLM_MODE", "auto")).lower()
        if requested not in {"auto", "live", "mock"}:
            raise ValueError("CYNBIT_LLM_MODE must be one of: auto, live, mock")
        self.api_key = api_key or os.getenv("ANTHROPIC_API_KEY")
        self.model = model or os.getenv("CYNBIT_LLM_MODEL", DEFAULT_MODEL)
        self.max_tokens = int(os.getenv("CYNBIT_LLM_MAX_TOKENS", "4096"))
        self._mock = MockLLM()
        self._client = None

        if requested == "mock":
            self.mode = "mock"
        elif requested == "live":
            if not self.api_key:
                raise LLMError("CYNBIT_LLM_MODE=live but ANTHROPIC_API_KEY is not set.")
            self.mode = "live"
        else:
            self.mode = "live" if (self.api_key and self._anthropic_available()) else "mock"

    @staticmethod
    def _anthropic_available() -> bool:
        try:
            import anthropic  # noqa: F401
            return True
        except ImportError:
            return False

    @property
    def is_live(self) -> bool:
        return self.mode == "live"

    def describe(self) -> str:
        return f"Live LLM ({self.model})" if self.is_live else "Offline mock engine (no API key)"

    def generate(self, task: str, system: str, user: str, context: Optional[dict] = None) -> str:
        if not self.is_live:
            return self._mock.generate(task=task, context=context or {})
        try:
            if self._client is None:
                import anthropic
                self._client = anthropic.Anthropic(api_key=self.api_key)
            resp = self._client.messages.create(
                model=self.model, max_tokens=self.max_tokens, system=system,
                messages=[{"role": "user", "content": user}])
            return "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
        except Exception as exc:  # network, auth, rate limit, etc.
            raise LLMError(f"{type(exc).__name__}: {exc}") from exc

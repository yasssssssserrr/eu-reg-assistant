"""Optional NVIDIA NeMo Guardrails adapter (enabled via GUARDRAILS_BACKEND=nemo).

Layered defense-in-depth design:
1. Always runs fast deterministic Layer-1 `inspect_input()` first (Unicode normalization,
   GDPR PII redaction BEFORE sending anything to NeMo, and 0ms blocking of obvious attacks).
2. Then invokes NVIDIA NeMo Guardrails (`LLMRails`) with input rails ONLY (`rails.input=True`,
   `output=False`, `dialog=False`) so Colang + semantic self-check rails catch paraphrased
   jailbreaks without replacing our structured JSON RAG or deterministic citation/numeric verifier.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

from eu_reg_assistant.ai_guardrails import InputGuardResult, inspect_input
from eu_reg_assistant.config import Settings

InputGuardFn = Callable[[str, int], InputGuardResult]


def _load_nemo_rails(
    config_path: Path,
    *,
    engine: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
) -> Any:
    """Lazy-load NVIDIA NeMo Guardrails so default installs stay lightweight (<200 MB RAM)."""
    try:
        from nemoguardrails import LLMRails, RailsConfig
    except ImportError as exc:
        raise RuntimeError(
            "GUARDRAILS_BACKEND=nemo requires the optional `nemo` extra. "
            "Install it with: uv sync --extra nemo"
        ) from exc

    config = RailsConfig.from_path(str(config_path))
    if config.models:
        main_model = config.models[0]
        if engine:
            main_model.engine = engine
        if model:
            main_model.model = model
        params = dict(main_model.parameters or {})
        if base_url:
            params["base_url"] = base_url
        if api_key:
            params["openai_api_key"] = api_key
        if params:
            main_model.parameters = params
    return LLMRails(config)


class NemoInputGuard:
    """Defense-in-depth input guardrail combining deterministic checks + NVIDIA NeMo input rails."""

    def __init__(
        self,
        *,
        config_path: Path,
        engine: str | None = None,
        model: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        rails: Any | None = None,
    ) -> None:
        self.config_path = config_path
        self._engine = engine
        self._model = model
        self._base_url = base_url
        self._api_key = api_key
        self._rails = rails
        self._lock = threading.Lock()

    def _get_rails(self) -> Any:
        if self._rails is None:
            with self._lock:
                if self._rails is None:
                    self._rails = _load_nemo_rails(
                        self.config_path,
                        engine=self._engine,
                        model=self._model,
                        base_url=self._base_url,
                        api_key=self._api_key,
                    )
        return self._rails

    def __call__(self, query: str, max_chars: int = 1000) -> InputGuardResult:
        # Step 1: Deterministic anti-obfuscation, GDPR PII redaction, and fast attack block
        base = inspect_input(query, max_chars=max_chars)
        if base.action == "block":
            return base

        # Step 2: NVIDIA NeMo semantic/Colang input rails (input rails only)
        rails = self._get_rails()
        try:
            response = rails.generate(
                messages=[{"role": "user", "content": base.sanitized_query}],
                options={
                    "rails": {"input": True, "output": False, "dialog": False},
                    "log": {"activated_rails": True},
                },
            )
        except Exception as exc:
            # NeMo raises InputRailException when enable_rails_exceptions=true blocks an input
            if exc.__class__.__name__ == "InputRailException":
                return InputGuardResult(
                    action="block",
                    sanitized_query=base.sanitized_query,
                    pii_redacted=base.pii_redacted,
                    flags=[*base.flags, "nemo_input_rail_blocked"],
                )
            raise

        # Also inspect activated rail logs in case exceptions are disabled in a custom config
        activated = getattr(getattr(response, "log", None), "activated_rails", None) or []
        for rail in activated:
            if getattr(rail, "type", "") == "input" and getattr(rail, "stop", False):
                return InputGuardResult(
                    action="block",
                    sanitized_query=base.sanitized_query,
                    pii_redacted=base.pii_redacted,
                    flags=[*base.flags, "nemo_input_rail_blocked"],
                )

        return InputGuardResult(
            action=base.action,
            sanitized_query=base.sanitized_query,
            pii_redacted=base.pii_redacted,
            flags=[*base.flags, "nemo_input_rail_passed"],
        )


def build_input_guard(settings: Settings) -> InputGuardFn:
    """Return either the lightweight deterministic input guard or the layered NeMo input guard."""
    if settings.guardrails_backend == "nemo":
        if settings.llm_provider == "openai" and not settings.openai_api_key:
            raise ValueError(
                "OPENAI_API_KEY must be set when GUARDRAILS_BACKEND=nemo and LLM_PROVIDER=openai"
            )
        engine = "ollama" if settings.llm_provider == "ollama" else "openai"
        model = (
            settings.ollama_model if settings.llm_provider == "ollama" else settings.openai_model
        )
        base_url = (
            settings.ollama_base_url
            if settings.llm_provider == "ollama"
            else settings.openai_base_url
        )
        return NemoInputGuard(
            config_path=Path(settings.nemo_config_path),
            engine=engine,
            model=model,
            base_url=base_url,
            api_key=settings.openai_api_key if settings.llm_provider == "openai" else None,
        )
    return lambda query, max_chars: inspect_input(query, max_chars=max_chars)

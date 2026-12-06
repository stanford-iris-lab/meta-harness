"""LLM abstraction for memory systems.

Thin wrapper around llm-provider with GPT-OSS harmony parsing and an on-disk response cache.
"""

import hashlib
import json
import logging
import os
import threading
from pathlib import Path
from typing import Any, Protocol

from llm_provider import LLM as ProviderLLM
from openai_harmony import HarmonyEncodingName, Role, load_harmony_encoding

logger = logging.getLogger(__name__)

CACHE_DIR = Path(
    os.path.expanduser(
        os.environ.get(
            "TEXT_CLASSIFICATION_LLM_CACHE_DIR",
            "~/.cache/text-classification/llm",
        )
    )
)
CACHE_VERSION = 2

# OpenAI models from these families accept only their default temperature.
DEFAULT_TEMPERATURE_ONLY = ("gpt-5", "gpt-6")

MAX_PROMPT_CHARS = 224_000

_HARMONY_ENC = None


def _get_harmony_enc():
    """Lazy-load harmony encoder to avoid import overhead when not using GPT-OSS."""
    global _HARMONY_ENC
    if _HARMONY_ENC is None:
        _HARMONY_ENC = load_harmony_encoding(HarmonyEncodingName.HARMONY_GPT_OSS)
    return _HARMONY_ENC


def parse_harmony_response(raw_content: str) -> str:
    """Parse GPT-OSS harmony format, extracting final channel content.

    Returns the 'final' channel content, or raw content if parsing fails.
    """
    enc = _get_harmony_enc()
    try:
        tokens = enc.encode(raw_content, allowed_special="all")
        parsed = enc.parse_messages_from_completion_tokens(
            tokens, role=Role.ASSISTANT, strict=False
        )

        for msg in parsed:
            if msg.channel == "final":
                return "".join(c.text for c in msg.content if hasattr(c, "text"))

        if parsed:
            return "".join(c.text for c in parsed[-1].content if hasattr(c, "text"))
    except Exception:
        pass

    return raw_content


def provider_route(model: str, api_base: str | None = None) -> str:
    """Return the llm-provider route for a model name.

    A custom OpenAI-compatible endpoint is served through llm-provider's unmetered `local/` route,
    and a leading `openai/` is dropped because llm-provider names OpenAI models without it.
    """
    if api_base:
        os.environ["LOCAL_BASE_URL"] = api_base
        return model if model.startswith("local/") else f"local/{model}"
    return model.removeprefix("openai/")


class LLMCallable(Protocol):
    """Protocol for LLM call functions."""

    def __call__(self, prompt: str) -> str: ...


class LLM:
    """LLM caller backed by llm-provider, which handles retries, spend caps and its call ledger.

    Responses are cached on disk by model, prompt and sampling settings. Each thread gets its own
    llm-provider client, so calls from a thread pool keep exact token counts.
    """

    def __init__(
        self,
        model: str = "gemini/gemini-3.5-flash-lite",
        api_base: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        max_workers: int = 32,
    ):
        self.model = model
        self.api_base = api_base
        self.route = provider_route(model, api_base)
        self.is_gpt_oss = "gpt-oss" in model.lower()
        self.max_workers = max_workers

        self._model_kwargs: dict[str, Any] = {}
        if self.route.startswith(DEFAULT_TEMPERATURE_ONLY):
            self.temperature = None
            if temperature not in (None, 1.0):
                logger.info(
                    "%s accepts only its default temperature; ignoring %s",
                    model,
                    temperature,
                )
        else:
            if temperature is None:
                temperature = 1.0 if self.is_gpt_oss else 0.0
            self.temperature = temperature
            self._model_kwargs["temperature"] = temperature

        # A hosted model uses llm-provider's per-model default; a local server needs an explicit limit.
        if max_tokens is None and api_base is not None:
            max_tokens = 16384 if self.is_gpt_oss else 4096
        self.max_tokens = max_tokens
        if max_tokens is not None:
            self._model_kwargs["max_tokens"] = max_tokens

        self._system_prompt = "Reasoning: medium" if self.is_gpt_oss else None

        self._thread = threading.local()
        self._providers: list[ProviderLLM] = []
        self._lock = threading.Lock()
        self.total_calls = 0
        CACHE_DIR.mkdir(parents=True, exist_ok=True)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def _provider(self) -> ProviderLLM:
        provider = getattr(self._thread, "provider", None)
        if provider is None:
            provider = ProviderLLM(self.route, max_concurrent=self.max_workers)
            self._thread.provider = provider
            with self._lock:
                self._providers.append(provider)
        return provider

    @property
    def total_input_tokens(self):
        return sum(p.total_input_tokens for p in self._providers)

    @property
    def total_output_tokens(self):
        return sum(p.total_output_tokens for p in self._providers)

    @property
    def total_cost(self):
        return sum(p.total_cost for p in self._providers)

    def _truncate(self, prompt: str) -> str:
        if len(prompt) > MAX_PROMPT_CHARS:
            original_len = len(prompt)
            half = MAX_PROMPT_CHARS // 2
            prompt = prompt[:half] + "\n\n... [TRUNCATED] ...\n\n" + prompt[-half:]
            logger.warning(
                "Prompt truncated: %d -> %d chars (limit %d)",
                original_len,
                len(prompt),
                MAX_PROMPT_CHARS,
            )
        return prompt

    def _cache_path(self, prompt: str) -> Path:
        payload = {
            "version": CACHE_VERSION,
            "route": self.route,
            "api_base": self.api_base,
            "system_prompt": self._system_prompt,
            "prompt": prompt,
            "kwargs": self._model_kwargs,
        }
        digest = hashlib.sha256(
            json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
        ).hexdigest()
        return CACHE_DIR / f"{digest}.json"

    def _load_cache(self, path: Path) -> str | None:
        try:
            return json.loads(path.read_text())["content"]
        except (OSError, json.JSONDecodeError, KeyError):
            return None

    def _save_cache(self, path: Path, content: str) -> None:
        tmp = path.with_suffix(f".{threading.get_ident()}.tmp")
        try:
            tmp.write_text(json.dumps({"content": content}))
            tmp.replace(path)
        except OSError:
            pass

    def _finish(self, content: str) -> str:
        return parse_harmony_response(content) if self.is_gpt_oss else content

    def __call__(self, prompt: str) -> str:
        """Single prompt call. Safe to call from several threads."""
        prompt = self._truncate(prompt)
        with self._lock:
            self.total_calls += 1

        path = self._cache_path(prompt)
        content = self._load_cache(path)
        if content is None:
            messages = []
            if self._system_prompt:
                messages.append({"role": "system", "content": self._system_prompt})
            messages.append({"role": "user", "content": prompt})
            content = self._provider().chat(messages, silent=True, **self._model_kwargs)
            self._save_cache(path, content)
        return self._finish(content)

    def get_usage(self) -> dict[str, Any]:
        """Return token usage stats and cost as billed through llm-provider."""
        return {
            "model": self.model,
            "calls": self.total_calls,
            "input_tokens": self.total_input_tokens,
            "output_tokens": self.total_output_tokens,
            "total_tokens": self.total_input_tokens + self.total_output_tokens,
            "estimated_cost_usd": round(self.total_cost, 4),
        }

    def reset_usage(self):
        """Reset token counters."""
        with self._lock:
            self.total_calls = 0
            for provider in self._providers:
                provider.total_input_tokens = 0
                provider.total_output_tokens = 0
                provider.total_cost = 0.0

    def batch(self, prompts: list[str]) -> list[str]:
        """Parallel batch call. Returns results in same order as prompts."""
        if not prompts:
            return []

        prompts = [self._truncate(p) for p in prompts]
        with self._lock:
            self.total_calls += len(prompts)

        paths = [self._cache_path(p) for p in prompts]
        contents = [self._load_cache(path) for path in paths]
        missing = [i for i, content in enumerate(contents) if content is None]
        if missing:
            results = self._provider().generate(
                [prompts[i] for i in missing],
                system_prompt=self._system_prompt,
                silent=True,
                **self._model_kwargs,
            )
            for i, result in zip(missing, results):
                contents[i] = result[0]
                self._save_cache(paths[i], result[0])
        return [self._finish(c) for c in contents]


def make_local_llm(
    model: str = "gpt-oss-120b",
    host: str = os.environ.get("LOCAL_LLM_HOST", "localhost"),
    port: int = int(os.environ.get("LOCAL_LLM_PORT", "30000")),
    max_tokens: int = 4096,
    max_workers: int = 16,
) -> LLM:
    """Create a local LLM caller against an OpenAI-compatible server.

    Usage:
        llm = make_local_llm()
        response = llm("Hello!")
    """
    return LLM(
        model=model,
        api_base=f"http://{host}:{port}/v1",
        max_tokens=max_tokens,
        max_workers=max_workers,
    )


def make_stub_llm(response: str = '{"reasoning": "stub", "final_answer": "stub"}'):
    """Create a stub LLM caller for testing."""
    return lambda prompt: response

"""LLM configuration and the httpx client for Ollama's /api/chat."""

import os
import time
from dataclasses import dataclass

import httpx

ATTEMPTS = 3


class LLMError(Exception):
    """The LLM server could not be reached or refused the request."""


@dataclass(frozen=True)
class LLMConfig:
    base_url: str
    model: str
    temperature: float
    max_tokens: int
    timeout_seconds: float
    # Name of the environment variable holding the key. The key itself is never
    # put in a config file or in the database.
    api_key_env: str | None = None
    num_ctx: int = 16384  # context window, in tokens
    think: bool = False   # thinking uses up max_tokens


def merge_llm_config(defaults: dict, overrides: dict) -> dict:
    """Apply an agent's LLM overrides on top of the defaults from settings.json."""
    merged = {**defaults, **overrides}
    # Do not send the default server's key to a different server.
    if "base_url" in overrides and "api_key_env" not in overrides:
        merged["api_key_env"] = None
    return merged


class LLMClient:
    """Safe to share between threads."""

    def __init__(self, transport: httpx.BaseTransport | None = None):
        self._http = httpx.Client(transport=transport)

    def close(self) -> None:
        self._http.close()

    def chat(self, config: LLMConfig, messages: list[dict], schema: dict) -> str:
        """Return the reply text. It is empty if max_tokens ran out while thinking."""
        headers = {}
        if config.api_key_env:
            key = os.environ.get(config.api_key_env)
            if not key:
                raise LLMError(f"environment variable {config.api_key_env} is not set")
            headers["Authorization"] = f"Bearer {key}"
        body = {
            "model": config.model,
            "messages": messages,
            "stream": False,
            "think": config.think,
            "format": schema,
            "options": {
                "temperature": config.temperature,
                "num_predict": config.max_tokens,
                "num_ctx": config.num_ctx,
            },
        }
        url = config.base_url.rstrip("/") + "/api/chat"
        for attempt in range(1, ATTEMPTS + 1):
            try:
                response = self._http.post(
                    url, json=body, headers=headers, timeout=config.timeout_seconds
                )
                response.raise_for_status()
                return response.json()["message"]["content"]
            except httpx.TimeoutException as error:
                raise LLMError(f"{url}: no reply in {config.timeout_seconds} s") from error
            except httpx.HTTPStatusError as error:
                problem = f"{url}: HTTP {response.status_code}: {response.text[:300]}"
                if response.status_code < 500 or attempt == ATTEMPTS:
                    raise LLMError(problem) from error
            except httpx.RequestError as error:
                if attempt == ATTEMPTS:
                    raise LLMError(f"{url}: {error}") from error
            except (ValueError, KeyError, TypeError) as error:
                raise LLMError(f"{url}: unexpected reply: {response.text[:300]}") from error
            time.sleep(attempt)
        raise AssertionError("unreachable")

"""Shared OpenAI-compatible client, safety limits, and structured tracing."""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import (
    APIConnectionError,
    APITimeoutError,
    InternalServerError,
    OpenAI,
    OpenAIError,
    RateLimitError,
)

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("open_models")
TRANSIENT_ERRORS = (APIConnectionError, APITimeoutError, InternalServerError, RateLimitError)


class ModelError(RuntimeError):
    """Base error for model calls."""


class BudgetExceeded(ModelError):
    """Raised before sending a request that exceeds the configured input budget."""


class InvalidModelOutput(ModelError):
    """Raised when model output fails validation."""


class StepLimitExceeded(ModelError):
    """Raised when a task exceeds its model-hop limit."""


class ConfigurationError(ModelError):
    """Raised when required runtime configuration is missing."""


@dataclass(frozen=True)
class ModelReply:
    content: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    duration_seconds: float

    @property
    def tokens_per_second(self) -> float:
        if self.duration_seconds <= 0:
            return 0.0
        return self.completion_tokens / self.duration_seconds


class TraceWriter:
    """Write one structured JSON event per line without storing prompts or secrets."""

    def __init__(self, task: str, directory: str | Path | None = None) -> None:
        self.task = task
        self.directory = Path(directory or os.getenv("TRACE_DIR", "traces"))

    def write(self, event: dict[str, Any]) -> None:
        record = {"task": self.task, "timestamp": time.time(), **event}
        self.directory.mkdir(parents=True, exist_ok=True)
        with (self.directory / f"{self.task}.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, sort_keys=True) + "\n")
        logger.info(json.dumps(record, sort_keys=True))


def estimate_tokens(text: str) -> int:
    """Conservative, dependency-free token estimate used for preflight budgets."""
    return (len(text) + 3) // 4


class ModelClient:
    def __init__(
        self,
        *,
        hosted: bool = False,
        trace: TraceWriter | None = None,
        timeout: float | None = None,
        max_input_tokens: int | None = None,
        max_output_tokens: int | None = None,
        sleep: Any = time.sleep,
    ) -> None:
        self.hosted = hosted
        self.trace = trace or TraceWriter("model")
        self.timeout = timeout or float(os.getenv("REQUEST_TIMEOUT_SECONDS", "30"))
        self.max_input_tokens = max_input_tokens or int(os.getenv("MAX_INPUT_TOKENS", "4096"))
        self.max_output_tokens = max_output_tokens or int(os.getenv("MAX_OUTPUT_TOKENS", "512"))
        self.sleep = sleep

        if hosted:
            api_key = os.getenv("OPENAI_API_KEY", "").strip()
            if not api_key:
                raise ConfigurationError("Set OPENAI_API_KEY in .env to use the hosted model.")
            base_url = os.getenv("HOSTED_BASE_URL", "https://api.openai.com/v1")
            self.model = os.getenv("HOSTED_MODEL", "gpt-4o-mini")
            self._client = OpenAI(api_key=api_key, base_url=base_url, timeout=self.timeout, max_retries=0)
        else:
            base_url = os.getenv("LOCAL_BASE_URL", "http://localhost:11434/v1")
            self.model = os.getenv("LOCAL_MODEL", "qwen2.5:7b-instruct")
            self._client = OpenAI(api_key="ollama", base_url=base_url, timeout=self.timeout, max_retries=0)

    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        task: str,
        max_tokens: int | None = None,
        max_attempts: int = 3,
    ) -> ModelReply:
        serialized = json.dumps(messages, ensure_ascii=True)
        input_tokens = estimate_tokens(serialized)
        if input_tokens > self.max_input_tokens:
            self.trace.write({
                "event": "budget_rejected",
                "input_tokens_estimate": input_tokens,
                "budget": self.max_input_tokens,
            })
            raise BudgetExceeded(
                f"Estimated input ({input_tokens} tokens) exceeds budget ({self.max_input_tokens})."
            )
        if max_attempts < 1 or max_attempts > 3:
            raise ValueError("max_attempts must be between 1 and 3.")

        output_limit = min(max_tokens or self.max_output_tokens, self.max_output_tokens)
        for attempt in range(1, max_attempts + 1):
            started = time.perf_counter()
            try:
                response = self._client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=0,
                    max_tokens=output_limit,
                )
                duration = time.perf_counter() - started
                choice = response.choices[0]
                content = choice.message.content
                if not isinstance(content, str) or not content.strip():
                    raise InvalidModelOutput("Model returned empty or non-text content.")
                usage = response.usage
                prompt_tokens = usage.prompt_tokens if usage else input_tokens
                completion_tokens = usage.completion_tokens if usage else estimate_tokens(content)
                self.trace.write({
                    "event": "model_call",
                    "provider": "hosted" if self.hosted else "local",
                    "model": self.model,
                    "task_name": task,
                    "attempt": attempt,
                    "status": "ok",
                    "duration_seconds": round(duration, 6),
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                })
                return ModelReply(content, self.model, prompt_tokens, completion_tokens, duration)
            except TRANSIENT_ERRORS as error:
                duration = time.perf_counter() - started
                timed_out = isinstance(error, APITimeoutError)
                self.trace.write({
                    "event": "model_call",
                    "provider": "hosted" if self.hosted else "local",
                    "model": self.model,
                    "task_name": task,
                    "attempt": attempt,
                    "status": "timeout" if timed_out else "transient_error",
                    "error_type": type(error).__name__,
                    "duration_seconds": round(duration, 6),
                })
                if timed_out:
                    logger.warning("Timeout fired for %s on attempt %d.", task, attempt)
                if attempt == max_attempts:
                    self.trace.write({
                        "event": "step_limit",
                        "task_name": task,
                        "limit": max_attempts,
                        "message": "Model retry limit reached.",
                    })
                    logger.error("Step limit reached for %s after %d attempts.", task, max_attempts)
                    raise ModelError(f"{task} failed after {max_attempts} attempts.") from error
                delay = min(0.5 * (2 ** (attempt - 1)), 4.0)
                self.trace.write({
                    "event": "retry_scheduled",
                    "task_name": task,
                    "attempt": attempt,
                    "next_attempt": attempt + 1,
                    "delay_seconds": delay,
                })
                logger.warning("Retrying %s after transient failure; attempt %d/%d.", task, attempt, max_attempts)
                self.sleep(delay)
            except OpenAIError as error:
                self.trace.write({
                    "event": "model_call",
                    "provider": "hosted" if self.hosted else "local",
                    "model": self.model,
                    "task_name": task,
                    "attempt": attempt,
                    "status": "failed",
                    "error_type": type(error).__name__,
                })
                raise ModelError(f"{task} failed with a non-retryable model API error.") from error

        self.trace.write({"event": "step_limit", "message": "Model attempt limit reached."})
        raise StepLimitExceeded(f"{task} exceeded the model attempt limit.")


def parse_json_object(raw: str, *, required: set[str], allowed: set[str] | None = None) -> dict[str, Any]:
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as error:
        raise InvalidModelOutput("Model output was not valid JSON.") from error
    if not isinstance(value, dict):
        raise InvalidModelOutput("Model output must be a JSON object.")
    if not required.issubset(value):
        raise InvalidModelOutput("Model output is missing required fields.")
    if allowed is not None and not set(value).issubset(allowed):
        raise InvalidModelOutput("Model output contains unexpected fields.")
    return value


def quarantine(trace: TraceWriter, task: str, reason: str) -> None:
    trace.write({"event": "quarantined_output", "task_name": task, "reason": reason})
    logger.warning("Quarantined invalid output for %s: %s", task, reason)


def retry_message(messages: list[dict[str, str]], reason: str) -> list[dict[str, str]]:
    return [*messages, {"role": "user", "content": f"Your last response failed validation ({reason}). Retry once, following the required format exactly."}]

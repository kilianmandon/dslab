"""Swiss AI chat/vision transport with a real wall-clock process deadline."""
from __future__ import annotations

import multiprocessing as mp
import os
from pathlib import Path
import time

from dotenv import load_dotenv

from .schema import strict_json
from .rate_limiter import RateLimiter

BASE_URL = "https://api.swissai.svc.cscs.ch/v1"

# Lives in the PARENT process and is shared by all threads (e.g. batch_processing.py).
# It must not be used inside _worker: each spawned child re-imports this module and would
# get its own, independent limiter.
_LIMITER = RateLimiter(max_concurrent=14, max_calls=12)

MAX_RATE_LIMIT_ATTEMPTS = 8      # 429 responses: wait (retry-after) and retry, up to this many requests
TRANSIENT_RETRIES = 1            # 5xx / connection / stream without completion marker: retry once
DEFAULT_RATE_LIMIT_WAIT = 15     # seconds, if the server sends no retry-after header


class ModelError(RuntimeError):
    """Safe to display: never includes request bodies, credentials or SDK errors."""


class ModelJSONError(ValueError):
    def __init__(self, message, response_text):
        super().__init__(message)
        self.response_text = response_text


def _key():
    load_dotenv(Path(__file__).resolve().parents[1] / ".env", override=False)
    key = os.environ.get("SWISSAI_RESEARCH_API_KEY", "").strip()
    if not key:
        raise ModelError("SWISSAI_RESEARCH_API_KEY is missing; run configure_key.py or set it in your shell")
    return key


def _retry_after(exc) -> float | None:
    """Seconds from a retry-after header, if the SDK exception carries a response."""
    try:
        value = exc.response.headers.get("retry-after")
        return float(value) if value else None
    except Exception:
        return None


def _worker(connection, request):
    """Runs in a child so a stalled network/stream cannot block the CLI forever.
    Rate limiting happens in the parent (see _LIMITER), not here."""
    telemetry = {"chunk_count": 0, "content_chars": 0, "reasoning_chars": 0,
                 "first_chunk_seconds": None}
    try:
        from openai import OpenAI
        client = OpenAI(api_key=_key(), base_url=BASE_URL, timeout=request["timeout"], max_retries=0)
        if request["operation"] == "models":
            connection.send({"ok": True, "models": sorted(m.id for m in client.models.list().data)})
        else:
            options = {}
            if request.get("reasoning_effort") is not None:
                options["reasoning_effort"] = request["reasoning_effort"]
            started = time.monotonic()
            response = client.chat.completions.create(
                model=request["model"], messages=request["messages"],
                max_tokens=request["max_tokens"], stream=True,
                response_format={"type": "json_object"}, **options,
            )
            parts, finish_reason, usage = [], None, None
            with response:
                for chunk in response:
                    if telemetry["first_chunk_seconds"] is None:
                        telemetry["first_chunk_seconds"] = round(time.monotonic() - started, 3)
                    telemetry["chunk_count"] += 1
                    if chunk.usage is not None:
                        usage = chunk.usage.model_dump()
                    for choice in chunk.choices:
                        if choice.index != 0:
                            continue
                        if choice.delta.content:
                            parts.append(choice.delta.content)
                            telemetry["content_chars"] += len(choice.delta.content)
                        reasoning = getattr(choice.delta, "reasoning", None) or getattr(choice.delta, "reasoning_content", None)
                        if isinstance(reasoning, str):
                            telemetry["reasoning_chars"] += len(reasoning)
                        if choice.finish_reason is not None:
                            finish_reason = choice.finish_reason
            # Reasoning fields are never saved. The parent deadline still bounds
            # the whole stream, including time spent waiting for its next chunk.
            connection.send({"ok": True, "content": "".join(parts),
                             "finish_reason": finish_reason, "usage": usage, **telemetry})
    except Exception as exc:
        status = getattr(exc, "status_code", None)
        message = str(exc) if isinstance(exc, ModelError) else "Swiss AI request failed"
        connection.send({"ok": False, "error": message, "error_type": type(exc).__name__,
                         "http_status": status, "retry_after": _retry_after(exc), **telemetry})
    finally:
        connection.close()


def _bounded(request, timeout, worker=None):
    if timeout <= 0:
        raise ValueError("Timeout must be positive")
    context = mp.get_context("spawn")
    parent, child = context.Pipe(duplex=False)
    process = context.Process(target=worker or _worker, args=(child, request), daemon=True)
    started = time.monotonic()
    try:
        process.start()
        child.close()
        if not parent.poll(timeout):
            raise ModelError(f"Swiss AI request exceeded the {timeout:g}-second wall-clock deadline")
        try:
            result = parent.recv()
        except EOFError as exc:
            raise ModelError("Swiss AI request worker exited without a response") from exc
        result["elapsed_seconds"] = round(time.monotonic() - started, 3)
        return result
    finally:
        if process.pid is not None:
            process.join(timeout=0.2)
            if process.is_alive():
                process.terminate()
                process.join(timeout=2)
            if process.is_alive():
                process.kill()
                process.join(timeout=2)
        parent.close()
        child.close()


def _limited(request, timeout):
    """One request under the shared limiter. The slot is held for the whole request,
    including streaming, so max_concurrent counts requests actually in flight."""
    with _LIMITER:
        return _bounded(request, timeout)


def _require_ok(result):
    if not result["ok"]:
        status = result.get("http_status")
        suffix = f" (HTTP {status})" if status else f" ({result.get('error_type', 'unknown error')})"
        raise ModelError(result["error"] + suffix)


def _is_rate_limited(result) -> bool:
    return not result["ok"] and (result.get("http_status") == 429 or result.get("error_type") == "RateLimitError")


def _is_transient(result) -> bool:
    return (
        not result["ok"] and (result.get("http_status") in (500, 502, 503, 504)
                              or result.get("error_type") in ("APIConnectionError", "APITimeoutError"))
    ) or (result["ok"] and result.get("finish_reason") is None)


def _wait_for_rate_limit(result) -> float:
    """Block the shared limiter (all threads) for retry-after (+2 s) and return the wait."""
    wait = result.get("retry_after") or DEFAULT_RATE_LIMIT_WAIT
    _LIMITER.block_for(wait + 2)
    return wait


def list_models() -> list[str]:
    _key()
    for _ in range(MAX_RATE_LIMIT_ATTEMPTS):
        result = _limited({"operation": "models", "timeout": 30}, 35)
        if _is_rate_limited(result):
            _wait_for_rate_limit(result)
            continue
        _require_ok(result)
        return result["models"]
    raise ModelError(f"Swiss AI still rate limited after {MAX_RATE_LIMIT_ATTEMPTS} attempts")


class ModelClient:
    def __init__(self, model: str, timeout: float = 300, max_tokens: int = 12000,
                 reasoning_effort: str | None = "low"):
        _key()
        if not model or timeout <= 0 or type(max_tokens) is not int or max_tokens < 1:
            raise ValueError("A model, positive timeout and positive token budget are required")
        if reasoning_effort not in ("low", "medium", "high", "max", "xhigh", None):
            raise ValueError("Reasoning effort must be low, medium, high, max, xhigh or None")
        self.model, self.timeout, self.max_tokens = model, timeout, max_tokens
        self.reasoning_effort = reasoning_effort
        self.calls = []

    def json(self, messages: list[dict]) -> dict:
        request = {"operation": "chat", "timeout": self.timeout, "model": self.model,
                   "max_tokens": self.max_tokens, "messages": messages,
                   "reasoning_effort": self.reasoning_effort}
        # Rate limits (429) are waited out via the shared limiter and do not use up the single
        # retry for transient availability failures. Never switch providers/models.
        transient_retries_left = TRANSIENT_RETRIES
        for attempt in range(MAX_RATE_LIMIT_ATTEMPTS):
            started = time.monotonic()
            metadata = {"model": self.model, "attempt": attempt + 1,
                        "timeout_seconds": self.timeout, "max_tokens": self.max_tokens,
                        "reasoning_effort": self.reasoning_effort,
                        "response_format": {"type": "json_object"}}
            try:
                result = _limited(request, self.timeout)
            except ModelError:
                self.calls.append({**metadata, "status": "deadline_or_worker_error",
                                   "elapsed_seconds": round(time.monotonic() - started, 3)})
                raise
            call = {k: v for k, v in result.items() if k != "content"} | metadata
            self.calls.append(call)

            if _is_rate_limited(result):
                wait = _wait_for_rate_limit(result)
                call["status"] = f"rate_limited_waited_{wait:g}s"
                continue
            if _is_transient(result) and transient_retries_left > 0:
                transient_retries_left -= 1
                call["status"] = "transient_retry"
                time.sleep(2)
                continue

            _require_ok(result)
            if result.get("finish_reason") is None:
                raise ModelError("Incomplete model response: Swiss AI stream ended without a completion marker; no partial response accepted")
            if result.get("finish_reason") != "stop":
                raise ModelError(f"Incomplete model response (finish_reason={result.get('finish_reason')}); no partial response accepted")
            if not isinstance(result.get("content"), str) or not result["content"].strip():
                raise ModelError("Swiss AI returned no final text; reasoning-only output is not accepted")
            try:
                value = strict_json(result["content"])
            except ValueError as error:
                raise ModelJSONError(f"Invalid final JSON: {error}; response prefix={result['content'][:100]!r}", result["content"]) from error
            if not isinstance(value, dict):
                raise ValueError("Model JSON must be an object")
            return value
        raise ModelError(f"Swiss AI still rate limited after {MAX_RATE_LIMIT_ATTEMPTS} attempts")
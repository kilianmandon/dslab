"""Swiss AI chat/vision transport with a real wall-clock process deadline."""
from __future__ import annotations

import multiprocessing as mp
import os
from pathlib import Path
import time

from dotenv import load_dotenv

from .schema import strict_json

BASE_URL = "https://api.swissai.svc.cscs.ch/v1"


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


def _worker(connection, request):
    """Runs in a child so a stalled network/stream cannot block the CLI forever."""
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
        connection.send({"ok": False, "error": message, "error_type": type(exc).__name__, "http_status": status, **telemetry})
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


def _require_ok(result):
    if not result["ok"]:
        status = result.get("http_status")
        suffix = f" (HTTP {status})" if status else f" ({result.get('error_type', 'unknown error')})"
        raise ModelError(result["error"] + suffix)


def list_models() -> list[str]:
    _key()
    result = _bounded({"operation": "models", "timeout": 30}, 35)
    _require_ok(result)
    return result["models"]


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
        # One bounded retry for transient availability failures; never switch providers/models.
        for attempt in range(2):
            started = time.monotonic()
            metadata = {"model": self.model, "attempt": attempt + 1,
                        "timeout_seconds": self.timeout, "max_tokens": self.max_tokens,
                        "reasoning_effort": self.reasoning_effort,
                        "response_format": {"type": "json_object"}}
            try:
                result = _bounded(request, self.timeout)
            except ModelError:
                self.calls.append({**metadata, "status": "deadline_or_worker_error", "elapsed_seconds": round(time.monotonic() - started, 3)})
                raise
            self.calls.append({k: v for k, v in result.items() if k != "content"} | metadata)
            transient = (
                not result["ok"] and (result.get("http_status") in (429, 500, 502, 503, 504)
                                      or result.get("error_type") in ("APIConnectionError", "APITimeoutError"))
            ) or (result["ok"] and result.get("finish_reason") is None)
            if transient and attempt == 0:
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
        raise ModelError("Swiss AI retry budget exhausted")

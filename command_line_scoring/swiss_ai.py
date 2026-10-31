"""Swiss AI chat adapter: complete PDF page images and text, no Files API."""
from __future__ import annotations

import base64
import json
import multiprocessing as mp
import time
from typing import Any

from exam_common import Config, ExamError, output_schema, sha256, strict_loads, validate_result
from pdf_inputs import PDFInput

MAX_PAGE_PIXELS = 4_000_000
JPEG_QUALITY = 75


def rendering_record(dpi: int) -> dict[str, Any]:
    return {"api": "chat.completions", "response_format": "json_object",
            "pdf_rendering": {"dpi": dpi, "max_page_pixels": MAX_PAGE_PIXELS,
                              "image_format": "jpeg", "jpeg_quality": JPEG_QUALITY,
                              "include_extracted_text": True}}


def pdf_content(pdf: PDFInput, role: str, dpi: int = 120) -> list[dict[str, Any]]:
    """Render the inspected bytes, never reopen a mutable source path."""
    if not 60 <= dpi <= 180:
        raise ExamError("Swiss AI PDF DPI must be in 60..180")
    if sha256(pdf.data) != pdf.sha256:
        raise ExamError("Swiss AI PDF snapshot hash differs from inspected bytes")
    try:
        import pymupdf
    except ImportError as exc:
        raise ExamError("Swiss AI scoring needs PyMuPDF; install requirements.txt") from exc
    content = []
    with pymupdf.open(stream=pdf.data, filetype="pdf") as document:
        if document.needs_pass or len(document) != pdf.page_count:
            raise ExamError("Swiss AI PDF snapshot page count or encryption differs from preflight")
        for number, page in enumerate(document, 1):
            area = max(page.rect.width * page.rect.height, 1)
            scale = min(dpi / 72, (MAX_PAGE_PIXELS / area) ** 0.5)
            pixels = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
            encoded = base64.b64encode(pixels.tobytes("jpeg", jpg_quality=JPEG_QUALITY)).decode("ascii")
            content.extend([
                {"type": "text", "text": f"SOURCE {role}; PHYSICAL PDF PAGE {number}/{pdf.page_count}. "
                 f"Extracted text (may omit handwriting and diagrams):\n{page.get_text(sort=True)}\n"
                 "END PAGE TEXT. The following image is the same physical page."},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{encoded}"}},
            ])
    return content


def read_stream(client: Any, request: dict[str, Any]) -> dict[str, Any]:
    """Collect final content and usage only; never retain model reasoning."""
    started = time.monotonic()
    parts, finish_reason, response_id, model, usage = [], None, None, None, None
    chunks = 0
    with client.chat.completions.create(**request) as stream:
        for chunk in stream:
            chunks += 1
            response_id = getattr(chunk, "id", None) or response_id
            model = getattr(chunk, "model", None) or model
            usage = getattr(chunk, "usage", None) or usage
            for choice in chunk.choices:
                if choice.index != 0:
                    continue
                delta = choice.delta
                if getattr(delta, "refusal", None):
                    raise ExamError("Swiss AI model refused; no grade saved")
                if getattr(delta, "tool_calls", None) or getattr(delta, "function_call", None):
                    raise ExamError("Swiss AI returned a tool call instead of grade JSON")
                if getattr(delta, "content", None):
                    parts.append(delta.content)
                if choice.finish_reason is not None:
                    finish_reason = choice.finish_reason
    if finish_reason != "stop":
        raise ExamError(f"Swiss AI response incomplete (finish_reason={finish_reason!r}); no partial grade saved")
    raw = "".join(parts)
    if not raw.strip():
        raise ExamError("Swiss AI returned no final grade JSON")
    meta = {"response_id": response_id, "reported_model": model,
            "elapsed_seconds": round(time.monotonic() - started, 3), "stream_chunks": chunks,
            "input_tokens": getattr(usage, "prompt_tokens", None),
            "output_tokens": getattr(usage, "completion_tokens", None)}
    return {"content": raw, "meta": meta}


def _worker(connection: Any, transport: dict[str, Any], request: dict[str, Any]) -> None:
    try:
        from openai import OpenAI
        with OpenAI(**transport) as client:
            result = read_stream(client, request)
        connection.send({"ok": True, **result})
    except Exception as exc:
        # SDK errors can include response/request bodies. Return safe metadata.
        connection.send({"ok": False, "message": str(exc) if isinstance(exc, ExamError) else "Swiss AI request failed",
                         "error_type": type(exc).__name__, "http_status": getattr(exc, "status_code", None)})
    finally:
        connection.close()


def bounded_stream(options: Any, request: dict[str, Any], *, worker: Any = None) -> dict[str, Any]:
    """Bound network retries and the entire stream, including stalled reads."""
    context = mp.get_context("spawn")
    parent, child = context.Pipe(duplex=False)
    transport = {"api_key": options.api_key, "base_url": options.endpoint,
                 "timeout": options.timeout, "max_retries": options.retries}
    process = context.Process(target=worker or _worker, args=(child, transport, request), daemon=True)
    try:
        process.start()
        child.close()
        if not parent.poll(options.timeout):
            raise ExamError(f"Swiss AI request exceeded the {options.timeout:g}-second wall-clock deadline")
        try:
            response = parent.recv()
        except EOFError as exc:
            raise ExamError("Swiss AI worker exited without a complete response") from exc
        if not response["ok"]:
            status = response.get("http_status")
            detail = f"HTTP {status}" if status else response["error_type"]
            raise ExamError(f"{response['message']} ({detail})")
        return response
    finally:
        parent.close()
        child.close()
        if process.pid is not None:
            if process.is_alive():
                process.terminate()
                process.join(timeout=2)
                if process.is_alive():
                    process.kill()
                    process.join(timeout=2)
            else:
                process.join(timeout=2)


def call_model(config: Config, options: Any, prompt: str,
               rubric: PDFInput, exam: PDFInput) -> tuple[dict[str, Any], dict[str, Any]]:
    print(f"  Rendering complete rubric ({rubric.page_count} pages) and exam ({exam.page_count} pages)...", flush=True)
    content = pdf_content(rubric, "approved rubric", options.pdf_dpi)
    content += pdf_content(exam, "student exam", options.pdf_dpi)
    content.append({"type": "text", "text": "The first document is the approved rubric; the second is one complete "
                    "student exam. Read every page and grade exactly the manifest items. Return only the required JSON."})
    instructions = prompt + "\n\nReturn one JSON object matching this required schema:\n" + json.dumps(output_schema(config))
    request = {"model": options.deployment,
               "messages": [{"role": "system", "content": instructions}, {"role": "user", "content": content}],
               "max_tokens": options.max_tokens, "stream": True,
               "stream_options": {"include_usage": True}, "response_format": {"type": "json_object"}}
    if options.effort:
        request["reasoning_effort"] = options.effort
    print("  Waiting for the Swiss AI scoring stream...", flush=True)
    response = bounded_stream(options, request)
    result = validate_result(strict_loads(response["content"]), config)
    meta = response["meta"]
    print(f"  Response received after {meta['elapsed_seconds']} s; {meta['response_id']}", flush=True)
    return result, meta

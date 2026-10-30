import base64
import multiprocessing
import tempfile
import time
from pathlib import Path
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import pymupdf

from rubricgen.pdfio import PDFDocument
from rubricgen.provider import ModelClient, ModelError, _bounded, _worker
from rubricgen.schema import strict_json, Criterion


def stall(connection, request):
    time.sleep(10)


class ProviderPdfTests(unittest.TestCase):
    @patch("rubricgen.provider._key", return_value="test-only")
    def test_stream_requests_json_and_keeps_counts_without_reasoning_text(self, key):
        class Connection:
            def send(self, result): self.result = result
            def close(self): pass
        class Stream:
            def __enter__(self): return self
            def __exit__(self, *args): pass
            def __iter__(self):
                for content, reasoning, finish in [(None, "reasoning must not be saved", None), ('{"ok":', None, None), ('true}', None, "stop")]:
                    yield SimpleNamespace(usage=None, choices=[SimpleNamespace(index=0, delta=SimpleNamespace(content=content, reasoning_content=reasoning), finish_reason=finish)])
        connection = Connection()
        with patch("openai.OpenAI") as factory:
            factory.return_value.chat.completions.create.return_value = Stream()
            request = {"operation": "chat", "model": "test", "messages": [], "max_tokens": 100,
                       "timeout": 1, "reasoning_effort": "xhigh"}
            _worker(connection, request)
            options = factory.return_value.chat.completions.create.call_args.kwargs
            self.assertTrue(options["stream"])
            self.assertEqual(options["response_format"], {"type": "json_object"})
            self.assertEqual(options["reasoning_effort"], "xhigh")
            self.assertEqual(options["max_tokens"], 100)
            _worker(connection, {**request, "reasoning_effort": None})
            self.assertNotIn("reasoning_effort", factory.return_value.chat.completions.create.call_args.kwargs)
        self.assertEqual(connection.result["content"], '{"ok":true}')
        self.assertEqual(connection.result["finish_reason"], "stop")
        self.assertEqual(connection.result["chunk_count"], 3)
        self.assertEqual(connection.result["content_chars"], len('{"ok":true}'))
        self.assertEqual(connection.result["reasoning_chars"], len("reasoning must not be saved"))
        self.assertGreaterEqual(connection.result["first_chunk_seconds"], 0)
        self.assertNotIn("reasoning must not be saved", repr(connection.result))

    @patch("rubricgen.provider._key", return_value="test-only")
    def test_reasoning_configuration_is_forwarded_and_recorded(self, key):
        for effort in ("low", "medium", "high", "max", "xhigh", None):
            with self.subTest(effort=effort):
                client = ModelClient("test", reasoning_effort=effort, max_tokens=48000)
                with patch("rubricgen.provider._bounded", return_value={"ok": True, "finish_reason": "stop", "content": '{"x":1}'}) as bounded:
                    self.assertEqual(client.json([]), {"x": 1})
                self.assertEqual(bounded.call_args.args[0]["reasoning_effort"], effort)
                self.assertEqual(client.calls[0]["reasoning_effort"], effort)
                self.assertEqual(bounded.call_args.args[0]["max_tokens"], 48000)
                self.assertEqual(client.calls[0]["max_tokens"], 48000)
                self.assertEqual(client.calls[0]["response_format"], {"type": "json_object"})
                self.assertNotIn("content", client.calls[0])
        self.assertEqual(ModelClient("test").reasoning_effort, "low")
        with self.assertRaisesRegex(ValueError, "Reasoning effort"):
            ModelClient("test", reasoning_effort="unsupported")

    @patch("rubricgen.provider._key", return_value="test-only")
    def test_output_allowance_must_be_a_positive_integer(self, key):
        for limit in (0, -1, True, 1.5, "24000"):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                ModelClient("test", max_tokens=limit)

    def test_actual_process_deadline_stops_stalled_worker(self):
        before = {p.pid for p in multiprocessing.active_children()}
        start = time.monotonic()
        with self.assertRaisesRegex(ModelError, "wall-clock deadline"):
            _bounded({}, 0.15, worker=stall)
        self.assertLess(time.monotonic() - start, 4)
        self.assertEqual({p.pid for p in multiprocessing.active_children()}, before)

    @patch("rubricgen.provider._key", return_value="test-only")
    def test_truncated_output_never_accepted(self, key):
        client = ModelClient("test", max_tokens=48000)
        with patch("rubricgen.provider._bounded", return_value={"ok": True, "finish_reason": "length", "content": '{"x":1}', "usage": None}) as bounded:
            with self.assertRaisesRegex(ModelError, "Incomplete model response"):
                client.json([])
        bounded.assert_called_once()
        self.assertEqual(bounded.call_args.args[0]["max_tokens"], 48000)
        self.assertEqual(client.calls[0]["max_tokens"], 48000)
        self.assertNotIn("content", client.calls[0])
        with patch("rubricgen.provider._bounded", side_effect=ModelError("deadline exceeded")):
            with self.assertRaisesRegex(ModelError, "deadline"):
                client.json([])
        self.assertEqual(client.calls[-1]["max_tokens"], 48000)

    @patch("rubricgen.provider.time.sleep")
    @patch("rubricgen.provider._key", return_value="test-only")
    def test_missing_finish_marker_retries_without_accepting_partial_json(self, key, sleep):
        client = ModelClient("test")
        results = [
            {"ok": True, "finish_reason": None, "content": '{"partial":true}'},
            {"ok": True, "finish_reason": "stop", "content": '{"complete":true}'},
        ]
        with patch("rubricgen.provider._bounded", side_effect=results) as bounded:
            self.assertEqual(client.json([]), {"complete": True})
        self.assertEqual(bounded.call_count, 2)
        sleep.assert_called_once_with(2)
        self.assertEqual([call["attempt"] for call in client.calls], [1, 2])
        self.assertTrue(all("content" not in call for call in client.calls))

    @patch("rubricgen.provider.time.sleep")
    @patch("rubricgen.provider._key", return_value="test-only")
    def test_missing_finish_marker_exhausts_existing_retry_budget(self, key, sleep):
        incomplete = {"ok": True, "finish_reason": None, "content": '{"partial":true}'}
        for first in (incomplete, {"ok": False, "http_status": 503, "error": "Unavailable"}):
            with self.subTest(first=first):
                client = ModelClient("test")
                with patch("rubricgen.provider._bounded", side_effect=[first, incomplete]) as bounded:
                    with self.assertRaisesRegex(ModelError, "stream ended without a completion marker"):
                        client.json([])
                self.assertEqual(bounded.call_count, 2)
                self.assertEqual(len(client.calls), 2)

    def test_json_reasoning_fences_and_unsafe_numbers(self):
        self.assertEqual(strict_json('<think>private reasoning</think>\n```json\n{"a":1}\n```'), {"a": 1})
        for invalid in ['{"a":1,"a":2}', '{"x":NaN}', 'Here: {"x":1}', '<think>unfinished', '```json\n{"x":']:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                strict_json(invalid)

    def test_scanned_and_vector_pages_both_provided_as_images(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "pages.pdf"
            doc = pymupdf.open()
            page = doc.new_page()
            page.insert_text((30, 50), "text appears exactly once")
            page.draw_circle((200, 200), 30)
            pixels = page.get_pixmap()
            blank = doc.new_page()
            blank.insert_image(blank.rect, pixmap=pixels)
            doc.save(path)
            source = PDFDocument(path)
            self.addCleanup(source.close)
            content = source.content(role="exam")
            self.assertEqual([x["type"] for x in content], ["text", "image_url", "text", "image_url"])
            self.assertEqual(content[0]["text"].count("text appears exactly once"), 1)
            for item in content[1::2]:
                self.assertTrue(base64.b64decode(item["image_url"]["url"].split(",", 1)[1]).startswith(b"\xff\xd8"))
            self.assertNotIn("text appears exactly once", content[2]["text"])
            with self.assertRaises(ValueError):
                source.content([3])

    def test_exact_score_policy_validation(self):
        data = dict(criterion_id="1.a.a", name="Result", max_points=2.0, rule="Test", reference_answer="2", score_mode="step", score_step=0.3)
        with self.assertRaises(ValueError):
            Criterion.model_validate(data)
        data["score_step"] = 0.5
        self.assertEqual(Criterion.model_validate(data).max_points, 2)


if __name__ == "__main__":
    unittest.main()

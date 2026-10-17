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
    def test_stream_retains_only_final_content_and_finish_reason(self, key):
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
            _worker(connection, {"operation": "chat", "model": "test", "messages": [], "max_tokens": 100, "timeout": 1})
            self.assertTrue(factory.return_value.chat.completions.create.call_args.kwargs["stream"])
        self.assertEqual(connection.result["content"], '{"ok":true}')
        self.assertEqual(connection.result["finish_reason"], "stop")

    def test_actual_process_deadline_stops_stalled_worker(self):
        before = {p.pid for p in multiprocessing.active_children()}
        start = time.monotonic()
        with self.assertRaisesRegex(ModelError, "wall-clock deadline"):
            _bounded({}, 0.15, worker=stall)
        self.assertLess(time.monotonic() - start, 4)
        self.assertEqual({p.pid for p in multiprocessing.active_children()}, before)

    @patch("rubricgen.provider._key", return_value="test-only")
    def test_truncated_output_never_accepted(self, key):
        client = ModelClient("test")
        with patch("rubricgen.provider._bounded", return_value={"ok": True, "finish_reason": "length", "content": '{"x":1}', "usage": None}):
            with self.assertRaisesRegex(ModelError, "Incomplete model response"):
                client.json([])
        self.assertNotIn("content", client.calls[0])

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

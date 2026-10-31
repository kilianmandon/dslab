"""Swiss adapter regressions using synthetic PDFs and fake streamed output."""
from __future__ import annotations

import base64
import copy
from dataclasses import replace
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import pymupdf

import exam_common as common
from pdf_inputs import PDFInput, read_pdf, validate_rubric
import prepare_exam as prepare
import score_exams as scorer
import swiss_ai
from test_toolkit import Workspace, quiet


class FakeStream:
    def __init__(self, chunks):
        self.chunks = chunks
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.closed = True

    def __iter__(self):
        return iter(self.chunks)


class FakeChatClient:
    def __init__(self, raw, finish_reason="stop", *, refusal=None, tool_calls=None):
        midpoint = len(raw) // 2
        self.requests = []
        self.stream = FakeStream([
            self.chunk(raw[:midpoint], refusal=refusal, tool_calls=tool_calls),
            self.chunk(raw[midpoint:], finish_reason=finish_reason),
            SimpleNamespace(id="chat-synthetic", model="reported-swiss-model", choices=[],
                            usage=SimpleNamespace(prompt_tokens=123, completion_tokens=456)),
        ])
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    @staticmethod
    def chunk(content, finish_reason=None, *, refusal=None, tool_calls=None):
        delta = SimpleNamespace(content=content, refusal=refusal, tool_calls=tool_calls,
                                reasoning_content="PRIVATE REASONING MUST NEVER BE SAVED")
        return SimpleNamespace(id="chat-synthetic", model="reported-swiss-model", usage=None,
                               choices=[SimpleNamespace(index=0, delta=delta, finish_reason=finish_reason)])

    def create(self, **request):
        self.requests.append(request)
        return self.stream


def stalled_worker(connection, transport, request):
    time.sleep(5)


class SwissTests(Workspace):
    def setUp(self):
        super().setUp()
        self.options = scorer.Settings("swissai", "https://api.swissai.svc.cscs.ch/v1", "synthetic-model",
                                       "low", 48000, 600, 2, "", "SYNTHETIC_KEY", 120)
        self.rubric = validate_rubric(self.config)
        self.exam = read_pdf(self.root / "RawExams/Exam001.pdf")
        self.prompt = self.config.file("prompt").read_text()

    def test_settings_precedence_and_swiss_only_fallback(self):
        # Synthetic .env files only; do not touch this checkout's credentials.
        fake_script = Path(self.temp.name) / "command_line_scoring/score_exams.py"
        fallback = Path(self.temp.name) / "rubric-generation/.env"
        fallback.parent.mkdir()
        fallback.write_text("SWISSAI_RESEARCH_API_KEY=FALLBACK_KEY\nSWISSAI_MODEL=fallback-model\n"
                            "SWISSAI_REASONING_EFFORT=medium\nUNRELATED_SETTING=ignore\n")
        (self.root / ".env").write_text("SCORING_PROVIDER=swissai\nSWISSAI_RESEARCH_API_KEY=EXAM_KEY\n"
                                         "SWISSAI_MODEL=exam-model\n")
        with patch.object(scorer, "__file__", str(fake_script)), patch.dict(os.environ, {"SWISSAI_MODEL": "shell-model"}, clear=True):
            options = scorer.settings(self.root)
            self.assertEqual(options.api_key, "EXAM_KEY")
            self.assertEqual(options.deployment, "shell-model")
            self.assertEqual(options.effort, "medium")
            self.assertNotIn("UNRELATED_SETTING", os.environ)
            self.assertEqual((options.max_tokens, options.timeout, options.pdf_dpi), (48000, 600, 120))
        (self.root / ".env").write_text("SCORING_PROVIDER=swissai\n")
        with patch.object(scorer, "__file__", str(fake_script)), patch.dict(os.environ, {}, clear=True):
            self.assertEqual(scorer.settings(self.root).api_key, "FALLBACK_KEY")

    def test_default_model_missing_key_and_invalid_dpi(self):
        with patch("dotenv.dotenv_values", return_value={}), patch.dict(os.environ, {
            "SCORING_PROVIDER": "swissai", "SWISSAI_RESEARCH_API_KEY": "SYNTHETIC_KEY"
        }, clear=True):
            options = scorer.settings(self.root)
            self.assertEqual(options.deployment, "RCP-AIaaS/zai-org/GLM-5.3-Flash")
            self.assertEqual(options.effort, "low")
            os.environ["SWISSAI_PDF_DPI"] = "59"
            with self.assertRaisesRegex(common.ExamError, "DPI"):
                scorer.settings(self.root)
            os.environ.pop("SWISSAI_RESEARCH_API_KEY")
            with self.assertRaisesRegex(common.ExamError, "SWISSAI_RESEARCH_API_KEY"):
                scorer.settings(self.root)

    def test_page_order_and_images_use_inspected_snapshot_not_path(self):
        with pymupdf.open() as document:
            for label in ("FIRST PAGE", "SECOND PAGE"):
                page = document.new_page(width=200, height=300)
                page.insert_text((20, 40), label)
            data = document.tobytes()
        path = self.root / "mutable.pdf"
        path.write_bytes(b"source changed after inspection")
        snapshot = PDFInput(path, data, 2, 0, common.sha256(data))
        content = swiss_ai.pdf_content(snapshot, "student exam")
        self.assertEqual([part["type"] for part in content], ["text", "image_url", "text", "image_url"])
        for index, label in enumerate(("FIRST PAGE", "SECOND PAGE")):
            self.assertIn(f"PHYSICAL PDF PAGE {index + 1}/2", content[index * 2]["text"])
            self.assertIn(label, content[index * 2]["text"])
            data = base64.b64decode(content[index * 2 + 1]["image_url"]["url"].split(",", 1)[1])
            with pymupdf.open(stream=data, filetype="jpeg") as image:
                self.assertGreater(image[0].rect.width, 0)
        with self.assertRaisesRegex(common.ExamError, "snapshot hash"):
            swiss_ai.pdf_content(replace(snapshot, sha256="wrong"), "exam")

    def test_stream_collects_final_text_usage_and_closes_without_reasoning(self):
        client = FakeChatClient(json.dumps(self.result))
        response = swiss_ai.read_stream(client, {"model": "synthetic"})
        self.assertEqual(json.loads(response["content"]), self.result)
        self.assertTrue(client.stream.closed)
        self.assertNotIn("PRIVATE REASONING", json.dumps(response))
        self.assertEqual(response["meta"]["reported_model"], "reported-swiss-model")
        self.assertEqual(response["meta"]["response_id"], "chat-synthetic")
        self.assertEqual((response["meta"]["input_tokens"], response["meta"]["output_tokens"]), (123, 456))

    def test_incomplete_refusal_tool_call_and_empty_stream_are_rejected(self):
        for client in (
            FakeChatClient("{}", finish_reason="length"),
            FakeChatClient("{}", finish_reason=None),
            FakeChatClient("{}", refusal="refused"),
            FakeChatClient("{}", tool_calls=[{"name": "unexpected"}]),
            FakeChatClient(""),
        ):
            with self.subTest(client=client), self.assertRaises(common.ExamError):
                swiss_ai.read_stream(client, {})
            self.assertTrue(client.stream.closed)

    def test_stalled_worker_is_terminated_by_wall_clock_deadline(self):
        started = time.monotonic()
        with self.assertRaisesRegex(common.ExamError, "wall-clock deadline"):
            swiss_ai.bounded_stream(replace(self.options, timeout=0.2), {}, worker=stalled_worker)
        self.assertLess(time.monotonic() - started, 3)

    def test_worker_start_failure_preserves_original_error(self):
        def fail_start():
            raise OSError("synthetic process startup failure")

        connection = SimpleNamespace(close=lambda: None)
        process = SimpleNamespace(start=fail_start, pid=None)
        context = SimpleNamespace(Pipe=lambda **_: (connection, connection), Process=lambda **_: process)
        with patch.object(swiss_ai.mp, "get_context", return_value=context):
            with self.assertRaisesRegex(OSError, "synthetic process startup failure"):
                swiss_ai.bounded_stream(self.options, {})

    def fake_transport(self, client):
        return lambda options, request: {"ok": True, **swiss_ai.read_stream(client, request)}

    def test_request_contains_all_rubric_and_exam_pages_schema_and_settings(self):
        client = FakeChatClient(json.dumps(self.result))
        with patch.object(swiss_ai, "bounded_stream", side_effect=self.fake_transport(client)):
            result, _ = quiet(swiss_ai.call_model, self.config, self.options, self.prompt, self.rubric, self.exam)
        self.assertEqual(result, self.result)
        request = client.requests[0]
        self.assertTrue(request["stream"])
        self.assertEqual(request["response_format"], {"type": "json_object"})
        self.assertEqual(request["reasoning_effort"], "low")
        self.assertEqual(request["max_tokens"], 48000)
        self.assertIn('"human_review_recommended"', request["messages"][0]["content"])
        content = request["messages"][1]["content"]
        self.assertEqual(sum(p["type"] == "image_url" for p in content), self.rubric.page_count + self.exam.page_count)
        self.assertIn("SOURCE approved rubric", content[0]["text"])
        self.assertIn("SOURCE student exam", content[self.rubric.page_count * 2]["text"])

    def test_json_and_point_validation_are_not_bypassed(self):
        bad_score = copy.deepcopy(self.result)
        bad_score["grades"][0]["awarded_points"] = 9
        for raw in ("not JSON", json.dumps(bad_score)):
            client = FakeChatClient(raw)
            with patch.object(swiss_ai, "bounded_stream", side_effect=self.fake_transport(client)):
                with self.assertRaises(common.ExamError):
                    quiet(swiss_ai.call_model, self.config, self.options, self.prompt, self.rubric, self.exam)

    def test_end_to_end_no_files_api_provenance_resume_and_failure(self):
        raw = copy.deepcopy(self.config.raw)
        raw["approved_for_scoring"] = True
        self.save_config(raw)
        quiet(prepare.main, ["--config", str(self.path)])
        client = FakeChatClient(json.dumps(self.result))
        args = ["--config", str(self.path), "--exam", "Exam001.pdf"]
        out = self.root / "evals/Exam001.json"
        # Any parent-process SDK client or Files use is a failure.
        sdk = SimpleNamespace(OpenAI=lambda **_: self.fail("Swiss path instantiated the parent SDK client"))
        with patch.dict(sys.modules, {"openai": sdk}), patch.object(scorer, "settings", return_value=self.options), \
                patch.object(swiss_ai, "bounded_stream", side_effect=self.fake_transport(client)):
            self.assertEqual(quiet(scorer.main, args), 0)
            self.assertEqual(quiet(scorer.main, args), 0)
            self.assertEqual(len(client.requests), 1)
            with patch.object(scorer, "settings", return_value=replace(self.options, pdf_dpi=121)):
                with self.assertRaisesRegex(common.ExamError, "changed request"):
                    quiet(scorer.main, args)
        record = common.load_json(scorer.provenance_path(out))["fingerprint"]["request"]
        self.assertEqual(record["pdf_rendering"]["dpi"], 120)
        self.assertEqual(record["adapter_sha256"], common.sha256(Path(swiss_ai.__file__).read_bytes()))
        self.assertNotEqual(record["pymupdf_version"], "not-installed")
        self.assertNotIn(self.options.api_key, json.dumps(record))
        failed = FakeChatClient("{}", finish_reason="length")
        with patch.dict(sys.modules, {"openai": sdk}), patch.object(scorer, "settings", return_value=self.options), \
                patch.object(swiss_ai, "bounded_stream", side_effect=self.fake_transport(failed)):
            self.assertEqual(quiet(scorer.main, args + ["--output-dir", str(self.root / "failed")]), 1)
        self.assertFalse((self.root / "failed/Exam001.json").exists())
        self.assertFalse((self.root / "failed/.provenance/Exam001.json").exists())


if __name__ == "__main__":
    unittest.main()
